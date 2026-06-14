'''
Core logic for collecting and filtering feature data.
'''
import os
import subprocess
import xopen
import logging

log = logging.getLogger("mq")

def count_mt(seq):
    """
    Return the methylation count used for feature filtering.

    The metric matches the original pipeline: ``count("CG") + count("M")``.
    """
    return seq.count("CG") + seq.count("M")

def get_writer(filepath, use_gz, threads):
    """
    Open a plain-text writer or a ``pigz`` pipeline for the target file.

    Returns ``(handle, process, file_object)`` so callers can close every
    resource correctly.
    """
    if use_gz:
        cmd = ["pigz", "-p", str(threads)]
        f = open(filepath, "wb")
        p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=f)
        return p.stdin, p, f
    else:
        f = open(filepath, "w")
        return f, None, None

def run_collection(metadata_file, threshold, output_dir, temp_prefix, use_gz, threads):
    """
    Expand a metadata manifest into raw split-specific feature tables.

    Each retained row keeps the original feature columns and appends the sample
    label plus the source filename for later aggregation.
    """
    meta_entries = []
    try:
        with open(metadata_file, 'r') as f:
            for line in f:
                if not line.strip(): continue
                parts = line.strip().split()
                if len(parts) < 3:
                    log.warning(f"Skipping malformed metadata line: {line.strip()}")
                    continue
                meta_entries.append({
                    'path': parts[0],
                    'label': parts[1],
                    'split': parts[2]
                })
    except Exception as e:
        log.error(f"Failed to read metadata file: {e}")
        raise e

    splits = set(e['split'] for e in meta_entries)
    writers = {}
    temp_files = {}
    
    try:
        for s in splits:
            filename = f"{temp_prefix}_{s}.bed"
            out_path = os.path.join(output_dir, filename)
            temp_files[s] = out_path
            
            # Keep intermediate files uncompressed because Polars reads TSV faster than gz.
            writers[s] = get_writer(out_path, False, 1)
            log.info(f"Initialized temporary storage for '{s}': {out_path}")

        total_files = len(meta_entries)
        for i, entry in enumerate(meta_entries):
            fpath = entry['path']
            label = entry['label']
            split = entry['split']
            sample = os.path.basename(fpath)
            
            if not os.path.exists(fpath):
                log.error(f"Data file not found: {fpath}")
                continue
            
            log.info(f"[{i+1}/{total_files}] Collecting {sample} ({split})...")
            
            writer_handle, _, _ = writers[split]
            
            with xopen.xopen(fpath, 'r') as fin:
                for line in fin:
                    line = line.strip()
                    if not line: continue
                    parts = line.split('\t')
                    
                    if len(parts) <= 11:
                        continue
                    
                    seq = parts[11].upper()
                    
                    if count_mt(seq) >= threshold:
                        new_line = f"{line}\t{label}\t{sample}\n"
                        writer_handle.write(new_line)

    finally:
        for s, (handle, proc, f_obj) in writers.items():
            if proc:
                handle.close()
                proc.wait()
                f_obj.close()
            else:
                handle.close()

    return temp_files
