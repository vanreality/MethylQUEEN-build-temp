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

@click.command(name="download_mq")
@click.option("-o", "--output-dir", required=False, type=click.Path(), help=f"Directory to save the model and tokenizer. Default: {utils.get_default_model_path()}")
def download_mq_cmd(output_dir):
    """
    Download MethylQUEEN model and tokenizer from HuggingFace.
    Repo: Hokesday/MethylQUEEN
    """
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        log.error("Missing dependency 'huggingface_hub'. Please reinstall mq-tool.")
        sys.exit(1)

    # Default to the configured model directory when the user does not pass one.
    if not output_dir:
        output_dir = utils.get_default_model_path()

    if not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)

    log.info(f"Downloading Hokesday/MethylQUEEN to {output_dir} ...")
    
    try:
        # Snapshot the full repository so model weights and tokenizer stay in sync.
        snapshot_download(
            repo_id="Hokesday/MethylQUEEN",
            local_dir=output_dir,
            local_dir_use_symlinks=False,
            resume_download=True
        )
        log.info("Download completed successfully.")
        abs_path = os.path.abspath(output_dir)
        log.info(f"Model saved to: {abs_path}")
        
        # Remember the download location for later CLI invocations.
        utils.set_default_model_path(abs_path)
        log.info(f"Default model path updated to: {abs_path}")
    except Exception as e:
        log.error(f"Download failed: {e}")
        sys.exit(1)
