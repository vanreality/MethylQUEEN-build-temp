'''
Copyright (c) 2025-02-23 by LiMingyang, YiLab, Peking University.
Author: Li Mingyang
'''
import os
import sys
import shutil
import subprocess
import logging

# Prefer rich-click formatting when the optional dependency is available.
try:
    import rich_click as click
except ImportError:
    import click

from lib import utils
log = logging.getLogger("mq")

@click.command(name="assemble")
@click.option("-i", "--input-bam", required=True, type=click.Path(exists=True), help="Input BAM file.")
@click.option("-o", "--output-prefix", required=True, type=str, help="File path prefix for outputs.")
@click.option("-r", "--ref", required=True, type=click.Path(exists=True), help="Reference genome FASTA file.")
@click.option("-d", "--dmr-bed", required=False, type=click.Path(exists=True), help="DMRs BED file for filtering. If not specified, processes all reads.")
@click.option("-t", "--threads", default=10, show_default=True, help="Number of threads.")
@click.option("-q", "--mapq", default=60, show_default=True, help="Mapping quality threshold.")
@click.option("-p", "--pentabase-exe", default=None, required=False, help="Path to pentabase_conv executable. Default: search in PATH.")
@click.option("-k", "--keep-temp", required=False, type=click.Path(file_okay=False, writable=True), help="Directory to save intermediate files.")
def assemble_cmd(input_bam, output_prefix, ref, dmr_bed, threads, mapq, pentabase_exe, keep_temp):
    """
    Run the paired-end and single-end assembly pipeline.

    The command writes a merged paired-end BED file plus a separate BED file
    for reads that survive only in the single-end branch.
    """
    from lib import convert, assemble, assemble_single, insert_size

    utils.check_dependency("samtools")
    utils.check_dependency("awk")
    utils.check_dependency("sort")
    utils.check_dependency("uniq")
    
    # Resolve the Rust converter binary from PATH or a user-supplied location.
    if pentabase_exe is None:
        if shutil.which("pentabase_conv"):
            pentabase_exe = "pentabase_conv"
        elif os.path.exists("./pentabase_conv"):
             pentabase_exe = "./pentabase_conv"
        else:
             log.error("pentabase_conv not found in PATH or current directory. Please install correctly or use -p to specify path.")
             sys.exit(1)
    else:
        if not (os.path.isfile(pentabase_exe) and os.access(pentabase_exe, os.X_OK)) and not shutil.which(pentabase_exe):
             log.error(f"Executable {pentabase_exe} not found or not executable.")
             sys.exit(1)

    # Warn when the converter looks like a debug build because it is dramatically slower.
    real_path = shutil.which(pentabase_exe)
    if not real_path and os.path.exists(pentabase_exe):
        real_path = os.path.abspath(pentabase_exe)
    
    if real_path and os.path.exists(real_path):
        log.info(f"Using pentabase binary: {real_path}")
        try:
            size_mb = os.path.getsize(real_path) / (1024 * 1024)
            log.info(f"Binary size: {size_mb:.2f} MB")
            if size_mb > 50:
                log.warning("⚠️  WARNING: The pentabase_conv binary appears to be a DEBUG build (>50MB).")
                log.warning("   This causes extreme slowdowns (10x-100x).")
                log.warning("   Please reinstall with 'pip install .' ensuring a clean release build.")
        except Exception:
            pass
    # Derive final and intermediate paths from the requested output prefix.
    output_dir = os.path.dirname(os.path.abspath(output_prefix)) or "."
    prefix_basename = os.path.basename(output_prefix)
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)

    final_output_main = f"{output_prefix}.bed.gz"
    final_output_single = os.path.join(output_dir, f"single_end_{prefix_basename}.bed.gz")

    if keep_temp:
        intermediate_dir = keep_temp
        if not os.path.exists(intermediate_dir):
            try:
                os.makedirs(intermediate_dir, exist_ok=True)
            except OSError as e:
                log.error(f"Could not create temp directory: {e}")
                sys.exit(1)
        should_cleanup = False
        log.info(f"Intermediate files will be saved to: {intermediate_dir}")
    else:
        intermediate_dir = output_dir
        should_cleanup = True

    base = prefix_basename
    
    f_bam = os.path.join(intermediate_dir, f"{base}.filtered.bam")
    f_insert = os.path.join(intermediate_dir, f"{base}.insert_size.txt")
    f_conv = os.path.join(intermediate_dir, f"{base}.converted.bam")
    f_isect = os.path.join(intermediate_dir, f"{base}.intersect.bed.gz")
    f_temp_asm = os.path.join(intermediate_dir, f"{base}.temp_assembled.bed.gz")
    
    f_names = os.path.join(intermediate_dir, f"{base}.single.names.txt")
    f_s_bam = os.path.join(intermediate_dir, f"single_end_{base}.filtered.bam")
    f_s_insert = os.path.join(intermediate_dir, f"single_end_{base}.insert_size.txt")
    f_s_conv = os.path.join(intermediate_dir, f"single_end_{base}.converted.bam")
    f_s_isect = os.path.join(intermediate_dir, f"single_end_{base}.intersect.bed.gz")
    f_s_temp_asm = os.path.join(intermediate_dir, f"single_end_{base}.temp_assembled.bed.gz")

    try:
        # Phase 1: paired-end assembly.
        
        if dmr_bed:
            log.info("[Main 1/6] Filtering BAM with DMRs...")
            cmd_filter = [
                "samtools", "view", "-@", str(threads), "-q", str(mapq), "-L", dmr_bed,
                "-b", "-h", "-O", "BAM", "-o", f_bam, input_bam
            ]
        else:
            log.info("[Main 1/6] Filtering BAM (No DMRs specified, processing all)...")
            cmd_filter = [
                "samtools", "view", "-@", str(threads), "-q", str(mapq),
                "-b", "-h", "-O", "BAM", "-o", f_bam, input_bam
            ]
            
        subprocess.run(cmd_filter, check=True)
        subprocess.run(["samtools", "index", "-@", str(threads), f_bam], check=True)

        log.info("[Main 2/6] Collecting Insert Size...")
        # Use the absolute TLEN value as insert size and keep one entry per read name.
        cmd_ins = f"export LC_ALL=C; samtools view -@ {threads} {f_bam} | awk '{{print $1\"\\t\"($9>=0?$9:-$9)}}' | sort -S 4G --parallel={threads} -u -k1,1 > {f_insert}"
        subprocess.run(cmd_ins, shell=True, check=True)

        log.info("[Main 3/6] Converting Reads...")
        convert.run_conversion(input_bam=f_bam, output_bam=f_conv, reference=ref)
        
        # Pentabase expects a sorted BAM.
        log.info("[Main 3.5/6] Sorting Converted BAM...")
        sorted_conv = f_conv + ".tmp_sorted.bam"
        subprocess.run(["samtools", "sort", "-@", str(threads), "-o", sorted_conv, f_conv], check=True)
        shutil.move(sorted_conv, f_conv)
        subprocess.run(["samtools", "index", "-@", str(threads), f_conv], check=True)

        log.info("[Main 4/6] Generating Intersect BED...")
        cmd_penta = [
            pentabase_exe, "-b", f_conv, "-r", ref, "-o", f_isect,
            "--threads", str(threads), "--mapq", str(mapq)
        ]
        subprocess.run(cmd_penta, check=True)

        log.info("[Main 5/6] Assembling Reads...")
        assemble.run_assembly(input_file=f_isect, output_file=f_temp_asm, reference_fasta=ref)

        log.info(f"[Main 6/6] Adding Insert Size -> {final_output_main}")
        insert_size.run_add_insert_size(input_tb=f_temp_asm, size_table=f_insert, output_file=final_output_main)

        # Phase 2: rescue reads that only survive in the single-end branch.
        log.info("Starting Single-End Read Processing...")

        log.info("[Single 1/6] Identifying Single-End Reads...")
        assemble_single.run_naming(input_file=f_isect, output_file=f_names)

        log.info("[Single 2/6] Extracting Single-End BAM from Input...")
        cmd_grep = [
            "samtools", "view", "-@", str(threads), "-q", str(mapq), "-N", f_names,
            "-b", "-h", "-O", "BAM", "-o", f_s_bam, input_bam
        ]
        subprocess.run(cmd_grep, check=True)
        subprocess.run(["samtools", "index", "-@", str(threads), f_s_bam], check=True)

        log.info("[Single 3/6] Collecting Insert Size...")
        cmd_s_ins = f"samtools view {f_s_bam} | awk '{{print $1\"\\t\"sqrt($9*$9)}}' | sort -k1,1 | uniq > {f_s_insert}"
        subprocess.run(cmd_s_ins, shell=True, check=True)

        log.info("[Single 4/6] Converting...")
        convert.run_conversion(input_bam=f_s_bam, output_bam=f_s_conv, reference=ref)
        
        sorted_s_conv = f_s_conv + ".tmp_sorted.bam"
        subprocess.run(["samtools", "sort", "-@", str(threads), "-o", sorted_s_conv, f_s_conv], check=True)
        shutil.move(sorted_s_conv, f_s_conv)
        subprocess.run(["samtools", "index", "-@", str(threads), f_s_conv], check=True)

        log.info("[Single 5/6] Generating BED...")
        cmd_s_penta = [
            pentabase_exe, "-b", f_s_conv, "-r", ref, "-o", f_s_isect,
            "--threads", str(threads), "--mapq", str(mapq)
        ]
        subprocess.run(cmd_s_penta, check=True)

        log.info("[Single 6/6] Assembling...")
        assemble.run_assembly(input_file=f_s_isect, output_file=f_s_temp_asm, reference_fasta=ref)

        log.info(f"[Single 7/7] Adding Insert Size -> {final_output_single}")
        insert_size.run_add_insert_size(input_tb=f_s_temp_asm, size_table=f_s_insert, output_file=final_output_single)

        log.info("Pipeline completed successfully.")

    except subprocess.CalledProcessError as e:
        log.error(f"External command failed: {e}")
        sys.exit(1)
    except Exception as e:
        log.error(f"An error occurred: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    finally:
        if should_cleanup:
            log.info("Cleaning up intermediate files...")
            temp_files = [
                f_bam, f_bam + ".bai", f_insert, f_conv, f_conv + ".bai", f_isect, f_temp_asm,
                f_names, f_s_bam, f_s_bam + ".bai", f_s_insert, f_s_conv, f_s_conv + ".bai", f_s_isect, f_s_temp_asm
            ]
            for f in temp_files:
                if os.path.exists(f):
                    try:
                        os.remove(f)
                    except:
                        pass
