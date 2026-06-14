'''
Copyright (c) 2025-02-23 by LiMingyang, YiLab, Peking University.
Author: Li Mingyang
'''
import os
import sys
import subprocess
import logging

# Prefer rich-click formatting when the optional dependency is available.
try:
    import rich_click as click
except ImportError:
    import click

from lib import utils

log = logging.getLogger("mq")

@click.command(name="get_input")
@click.option("-i", "--input-bed", required=True, type=click.Path(exists=True), help="Input BED/BED.GZ file (from assemble step).")
@click.option("-d", "--dmr-bed", required=True, type=click.Path(exists=True), help="DMRs BED file for intersection.")
@click.option("-o", "--output", required=True, type=click.Path(), help="Output file path.")
@click.option("-t", "--threads", default=4, show_default=True, help="Number of threads for compression (only used if output is .gz).")
@click.option("-f", "--filter-dmr", required=False, type=click.Path(exists=True), help="Optional DMRs BED file for pre-filtering input reads.")
def get_input_cmd(input_bed, dmr_bed, output, threads, filter_dmr):
    """
    Intersect assembled reads with DMR regions and emit tokenization-ready rows.

    The output keeps each DMR feature row together with the overlapping read so
    downstream tokenization can recover both genomic and sequence metadata.
    """
    utils.check_dependency("bedtools")

    is_gz = output.endswith(".gz")
    if is_gz:
        utils.check_dependency("pigz")

    output_dir = os.path.dirname(os.path.abspath(output))
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)

    log.info("Running bedtools intersect...")
    log.info(f"  Input (-b): {input_bed}")
    if filter_dmr:
        log.info(f"  Filter (-f): {filter_dmr}")
    log.info(f"  DMR   (-a): {dmr_bed}")
    log.info(f"  Output    : {output}")
    if is_gz:
        log.info(f"  Compression: pigz (threads={threads})")

    if filter_dmr:
        # First restrict reads to the requested filter BED, then intersect with DMRs.
        cmd_base = f"bedtools intersect -a {input_bed} -b {filter_dmr} -wa -u | bedtools intersect -b - -a {dmr_bed} -wa -wb"
    else:
        cmd_base = f"bedtools intersect -b {input_bed} -a {dmr_bed} -wa -wb"

    if is_gz:
        cmd_full = f"{cmd_base} | pigz -p {threads} > {output}"
    else:
        cmd_full = f"{cmd_base} > {output}"

    try:
        # ``shell=True`` is required here because the workflow uses pipes and redirects.
        subprocess.run(cmd_full, shell=True, check=True)
        log.info("Intersection completed successfully.")
    except subprocess.CalledProcessError as e:
        log.error(f"Command failed: {cmd_full}")
        log.error(f"Error: {e}")
        sys.exit(1)
    except Exception as e:
        log.error(f"An error occurred: {e}")
        sys.exit(1)
