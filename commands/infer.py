'''
Copyright (c) 2025-02-23 by LiMingyang, YiLab, Peking University.
Author: Li Mingyang
'''
import os
import sys
import logging

# Prefer rich-click formatting when the optional dependency is available.
try:
    import rich_click as click
except ImportError:
    import click

from lib import utils
log = logging.getLogger("mq")

@click.command(name="infer")
@click.option("-f", "--file-path", required=True, type=click.Path(exists=True), help="Path to the tokenized dataset directory (Parquet files).")
@click.option("-m", "--modeldir", required=True, type=click.Path(exists=True), help="Path to the fine-tuned model checkpoint (contains adapter_model.bin).")
@click.option("--base-model", required=False, type=click.Path(exists=True), help=f"Path to the base model directory. Default: {utils.get_default_model_path()}")
@click.option("--dmr", required=False, type=click.Path(exists=True), help="DMR BED file. If provided, uses Multi-head model. If NOT provided, uses Standard model.")
@click.option("--num_heads", required=False, default=None, type=int, help="Specify the head for Multi-head model. Useful if the head number is inconsistent with DMR line number. If not provided, DMR line number is used.")
@click.option("-o", "--output-dir", required=True, type=click.Path(), help="Directory to save inference results.")
@click.option("-bsz", "--batch-size", default=256, show_default=True, help="Inference batch size.")
def infer_cmd(file_path, modeldir, base_model, dmr, output_dir, batch_size, num_heads):
    """Run inference with a fine-tuned adapter and its base model."""
    from lib import ft_infer
    import torch

    if not torch.cuda.is_available():
        log.warning("CUDA not available. Inference will run on CPU, which might be slow.")
    
    # Resolve the base model path before loading the LoRA adapter.
    if not base_model:
        default_path = utils.get_default_model_path()
        if os.path.exists(default_path):
            base_model = default_path
            log.info(f"Using default base model path: {base_model}")
        else:
            log.error("Base model path not specified and default path does not exist.")
            log.error("Please run 'mq download_mq' or specify '--base-model' manually.")
            sys.exit(1)

    # Interpret DMR heads the same way as training: BED line count maps to head count.
    if num_heads is None:
        if dmr:
            try:
                count = 0
                with open(dmr, 'r') as f:
                    for line in f:
                        line = line.strip()
                        if line and not line.startswith('#') and not line.startswith('track') and not line.startswith('browser'):
                            count += 1
                num_heads = count
                log.info(f"Calculated num_heads from {dmr}: {num_heads}")
            except Exception as e:
                log.error(f"Failed to read DMR file: {e}")
                sys.exit(1)
        else:
            log.info("No DMR file provided. Using standard classification head.")
    else:
        # User-facing values include the extra background head stored in the config.
        num_heads -= 1

    log.info("Starting Inference...")
    log.info(f"  Dataset: {file_path}")
    log.info(f"  Adapter: {modeldir}")
    log.info(f"  Base   : {base_model}")
    
    try:
        ft_infer.run_inference(
            file_path=file_path,
            modeldir=modeldir,
            base_model_path=base_model,
            num_heads=num_heads,
            output_dir=output_dir,
            batch_size=batch_size
        )
    except Exception as e:
        log.error(f"Inference failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
