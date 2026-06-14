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

# Reuse the standalone subcommands so the pipeline stays consistent with the CLI.
from commands.assemble import assemble_cmd
from commands.get_input import get_input_cmd
from commands.tokenize import tokenize_cmd
from commands.infer import infer_cmd

log = logging.getLogger("mq")

@click.command(name="infer_pipe")
@click.option("-i", "--input-bam", required=True, type=click.Path(exists=True), help="Input BAM file.")
@click.option("-o", "--output-dir", required=True, type=click.Path(), help="Directory to save final inference results.")
@click.option("-r", "--ref", required=True, type=click.Path(exists=True), help="Reference genome FASTA file.")
@click.option("-d", "--dmr-bed", required=True, type=click.Path(exists=True), help="DMRs BED file.")
@click.option("-m", "--model-dir", required=True, type=click.Path(exists=True), help="Path to fine-tuned model checkpoint (adapter).")
@click.option("--base-model", required=False, type=click.Path(exists=True), help=f"Path to base model. Default: {utils.get_default_model_path()}")
@click.option("-t", "--threads", default=10, show_default=True, help="Number of threads.")
@click.option("-q", "--mapq", default=60, show_default=True, help="Mapping quality threshold.")
@click.option("--filter-bed", required=True, type=click.Path(exists=True), help="BED file to filter reads (assemble) and sites (get_input).")
@click.option("--num-shards", default=4, show_default=True, help="Number of shards for tokenization.")
@click.option("--keep-temp", is_flag=True, default=False, help="Keep intermediate files.")
@click.pass_context
def infer_pipe_cmd(ctx, input_bam, output_dir, ref, dmr_bed, model_dir, base_model, threads, mapq, filter_bed, num_shards, keep_temp):
    """
    Run the full inference workflow from BAM to final predictions.

    This convenience wrapper is best suited to small or exploratory runs rather
    than large production batches.
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)
        
    temp_dir = os.path.join(output_dir, "temp_pipe")
    if not os.path.exists(temp_dir):
        os.makedirs(temp_dir, exist_ok=True)
        
    sample_name = os.path.splitext(os.path.basename(input_bam))[0]
    
    # Tokenizer assets normally live with the base model weights.
    tokenizer_path = base_model if base_model else utils.get_default_model_path()

    try:
        log.info("=== [Pipe 1/4] Assemble ===")
        assemble_prefix = os.path.join(temp_dir, sample_name)
        
        ctx.invoke(assemble_cmd, 
                   input_bam=input_bam, 
                   output_prefix=assemble_prefix, 
                   ref=ref, 
                   dmr_bed=filter_bed,
                   threads=threads, 
                   mapq=mapq,
                   pentabase_exe=None,
                   keep_temp=temp_dir if keep_temp else None)
        
        # Run paired-end and rescued single-end outputs through the same downstream stages.
        files_to_process = []
        pe_bed = f"{assemble_prefix}.bed.gz"
        se_bed = os.path.join(temp_dir, f"single_end_{sample_name}.bed.gz")

        if os.path.exists(pe_bed):
            files_to_process.append(("paired_end", pe_bed))
        if os.path.exists(se_bed):
            files_to_process.append(("single_end", se_bed))

        if not files_to_process:
            log.error("Assembly step failed: No output files found.")
            sys.exit(1)

        for run_type, bed_file in files_to_process:
            log.info(f"Processing {run_type} data: {bed_file}")
            run_output_dir = os.path.join(output_dir, run_type)
            if not os.path.exists(run_output_dir):
                os.makedirs(run_output_dir, exist_ok=True)

            log.info(f"=== [Pipe 2/4] Get Input ({run_type}) ===")
            intersect_bed = os.path.join(temp_dir, f"{sample_name}_{run_type}.intersect.bed")
            
            ctx.invoke(get_input_cmd,
                       input_bed=bed_file,
                       dmr_bed=dmr_bed,
                       output=intersect_bed,
                       threads=threads,
                       filter_dmr=filter_bed)

            log.info(f"=== [Pipe 3/4] Tokenize ({run_type}) ===")
            tokenized_dir = os.path.join(temp_dir, f"{sample_name}_{run_type}_tokenized")
            
            ctx.invoke(tokenize_cmd,
                       input_file=intersect_bed,
                       model_path=tokenizer_path,
                       label_mapping=None,
                       output_dir=tokenized_dir,
                       num_shards=num_shards,
                       num_proc=threads)

            log.info(f"=== [Pipe 4/4] Inference ({run_type}) ===")
            ctx.invoke(infer_cmd,
                       file_path=tokenized_dir,
                       modeldir=model_dir,
                       base_model=base_model,
                       dmr=dmr_bed,
                       output_dir=run_output_dir,
                       batch_size=256)

        log.info("Pipeline completed successfully.")

    except Exception as e:
        log.error(f"Pipeline failed: {e}")
        sys.exit(1)
    finally:
        if not keep_temp and os.path.exists(temp_dir):
            log.info(f"Cleaning up temporary directory: {temp_dir}")
            shutil.rmtree(temp_dir)
