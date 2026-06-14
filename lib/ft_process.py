'''
Refactored logic from 3.rmdup_addval_new.py using Polars.
Handles deduplication, aggregation and splitting.
'''
import polars as pl
import os
import logging
import shutil
import subprocess

log = logging.getLogger("mq")

def run_process(train_file, test_file, val_file, output_prefix, use_gz, threads):
    """
    Deduplicate collected feature rows and write shuffled split-specific outputs.
    """
    all_columns = [
        'chr_dmr', 'start_dmr', 'end_dmr', 'dmrn', 'dmrdir', 
        'chr', 'start', 'end', 'name', 'flag', 'dot', 'seq', 'insert_size', 
        'label', 'sample'
    ]

    def safe_read(fpath, type_name):
        """Read one split into Polars while preserving an empty-schema fallback."""
        if not fpath or not os.path.exists(fpath) or os.path.getsize(fpath) == 0:
            log.warning(f"Input file for {type_name} is empty or missing: {fpath}")
            schema = {col: pl.Utf8 for col in all_columns}
            return pl.DataFrame(schema=schema).with_columns(pl.lit(type_name).alias("traintype"))
        
        # Force TSV parsing because insert sizes may be mixed int/empty across rows.
        try:
            return pl.read_csv(
                fpath, 
                separator='\t', 
                has_header=False, 
                new_columns=all_columns,
                truncate_ragged_lines=True
            ).with_columns(pl.lit(type_name).alias("traintype"))
        except Exception as e:
            log.error(f"Error reading {type_name} file: {e}")
            return pl.DataFrame()

    log.info("Loading data into Polars...")
    dftr = safe_read(train_file, "train")
    dfte = safe_read(test_file, "test")
    dftv = safe_read(val_file, "val")

    df = dftr.vstack(dfte).vstack(dftv)
    
    if df.height == 0:
        log.error("No data available after loading files.")
        return

    log.info("Aggregating by [chr, start, end, seq, label, traintype]...")
    dfnew = df.group_by(['chr','start','end','seq','label', 'traintype']).agg([
        pl.col('name'), 
        pl.col('sample')
    ])

    log.info("Filtering ambiguous sequences...")
    # Remove ambiguous sequences that map to multiple labels or data splits.
    unique_df = dfnew.group_by(['chr', 'seq']).agg([
        pl.col('label').n_unique().alias('unique_types'),
        pl.col('start').n_unique().alias('unique_starts'),
        pl.col('end').n_unique().alias('unique_ends'),
        pl.col('traintype').n_unique().alias('unique_traintypes')
    ])

    filtered_unique_df = unique_df.filter(
        (pl.col('unique_types') == 1) & 
        (pl.col('unique_traintypes') == 1) & 
        (pl.col('unique_starts') == 1) & 
        (pl.col('unique_ends') == 1)
    ).select(['chr', 'seq'])

    result_df = dfnew.join(filtered_unique_df, on=['chr', 'seq'], how='inner').with_columns(
        (pl.col("name").cast(pl.List(pl.Utf8)).list.join(",")).alias("name"),
        (pl.col("sample").cast(pl.List(pl.Utf8)).list.join(",")).alias("sample")
    )
    
    # Keep DMR metadata and insert size in the grouping keys so final exports
    # still contain the full training feature schema after deduplication.
    group_keys = [
        'chr_dmr', 'start_dmr', 'end_dmr', 'dmrn', 'dmrdir', 
        'chr', 'start', 'end', 'flag', 'dot', 'seq', 'insert_size',
        'label', 'traintype'
    ]
    
    log.info("Refined Aggregation...")
    dfnew = df.group_by(group_keys).agg([
        pl.col('name'),
        pl.col('sample')
    ])
    
    unique_df = dfnew.group_by(['chr', 'seq']).agg([
        pl.col('label').n_unique().alias('unique_types'),
        pl.col('traintype').n_unique().alias('unique_traintypes')
    ])
    
    filtered_unique_df = unique_df.filter(
        (pl.col('unique_types') == 1) & 
        (pl.col('unique_traintypes') == 1)
    ).select(['chr', 'seq'])
    
    result_df = dfnew.join(filtered_unique_df, on=['chr', 'seq'], how='inner').with_columns(
        (pl.col("name").cast(pl.List(pl.Utf8)).list.join(",")).alias("name"),
        (pl.col("sample").cast(pl.List(pl.Utf8)).list.join(",")).alias("sample")
    )

    def write_split(split_name, suffix):
        """Write one split, optionally compressing it with ``pigz``."""
        out_path = f"{output_prefix}_{suffix}.bed"
        if use_gz: out_path += ".gz"
        
        subset = result_df.filter(pl.col("traintype") == split_name)
        if subset.height > 0:
            log.info(f"Writing {split_name} data to {out_path} ({subset.height} rows)...")
            subset = subset.select(all_columns)
            subset = subset.sample(fraction=1, seed=42)
            
            if use_gz:
                # Write an intermediate TSV, then compress it in parallel with pigz.
                temp_csv = out_path + ".tmp"
                subset.write_csv(temp_csv, include_header=False, separator='\t')
                subprocess.run(f"pigz -p {threads} -c {temp_csv} > {out_path}", shell=True, check=True)
                os.remove(temp_csv)
            else:
                subset.write_csv(out_path, include_header=False, separator='\t')
        else:
            log.warning(f"No data for split: {split_name}")

    write_split("train", "train")
    write_split("test", "test")
    write_split("val", "val")
