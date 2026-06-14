'''
Copyright (c) 2025-02-23 by LiMingyang, YiLab, Peking University.
Author: Li Mingyang
'''
import os
import sys
import logging
import shutil

# Prefer rich-click formatting when the optional dependency is available.
try:
    import rich_click as click
except ImportError:
    import click

from lib import utils
log = logging.getLogger("mq")

@click.command(name="collect_ftdata")
@click.option("-m", "--metadata", required=True, type=click.Path(exists=True), help="Metadata table (Path Label Split).")
@click.option("-o", "--output-dir", required=True, type=click.Path(), help="Directory to save all_*.bed files.")
@click.option("--threshold", default=0, show_default=True, help="Threshold for mTcount (CG + M count). Keep >= threshold.")
@click.option("-z", "--gz", is_flag=True, default=False, help="Compress final output files using pigz.")
@click.option("-t", "--threads", default=4, show_default=True, help="Threads for compression.")
def collect_ftdata_cmd(metadata, output_dir, threshold, gz, threads):
    """
    Build train/test/val feature tables from a metadata manifest.

    Each metadata row must contain ``path label split`` without a header. The
    pipeline filters by methylation count, appends label/sample metadata, then
    deduplicates and shuffles each split before writing the final BED files.
    """
    from lib import ft_collect, ft_process
    if gz:
        utils.check_dependency("pigz")

    if not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)

    # Keep raw collected rows separate from the final processed output files.
    temp_dir = os.path.join(output_dir, "temp_raw_collection")
    if not os.path.exists(temp_dir):
        os.makedirs(temp_dir, exist_ok=True)

    try:
        log.info("=== Phase 1: Collecting Raw Data ===")
        temp_files_map = ft_collect.run_collection(
            metadata_file=metadata,
            threshold=threshold,
            output_dir=temp_dir,
            temp_prefix="raw",
            use_gz=False,
            threads=threads
        )
        
        log.info("=== Phase 2: Processing & Aggregating ===")
        
        f_train = temp_files_map.get("train")
        f_test = temp_files_map.get("test")
        f_val = temp_files_map.get("val")
        
        final_prefix = os.path.join(output_dir, "all")
        
        ft_process.run_process(
            train_file=f_train,
            test_file=f_test,
            val_file=f_val,
            output_prefix=final_prefix,
            use_gz=gz,
            threads=threads
        )
        
        log.info("Collection and Processing Finished.")

    except Exception as e:
        log.error(f"Pipeline failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    finally:
        if os.path.exists(temp_dir):
            log.info(f"Removing temporary directory: {temp_dir}")
            shutil.rmtree(temp_dir)
