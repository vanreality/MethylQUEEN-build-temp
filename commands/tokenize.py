'''
Copyright (c) 2025-02-23 by LiMingyang, YiLab, Peking University.
Author: Li Mingyang
'''
import os
import sys
import logging
import shlex

# Prefer rich-click formatting when the optional dependency is available.
try:
    import rich_click as click
except ImportError:
    import click

from lib import utils
log = logging.getLogger("mq")

@click.command(name="tokenize")
@click.option("-i", "--input-file", required=True, type=click.Path(exists=True), help="Input BED file (from collect_ftdata or get_input).")
@click.option("-m", "--model-path", required=False, type=click.Path(exists=True), help=f"Path to the downloaded model/tokenizer directory. Default: {utils.get_default_model_path()}")
@click.option("-l", "--label-mapping", required=False, help="Label mapping dictionary string, e.g. \"{'normal':0, 'cancer':1}\". Optional if input has no labels.")
@click.option("-o", "--output-dir", required=True, type=click.Path(), help="Directory to save the tokenized dataset.")
@click.option("-s", "--num-shards", default=4, show_default=True, help="Number of shards for saving.")
@click.option("-p", "--num-proc", default=20, show_default=True, help="Number of processes.")
def tokenize_cmd(input_file, model_path, label_mapping, output_dir, num_shards, num_proc):
    """Tokenize BED-like feature tables into a sharded parquet dataset."""
    from lib import ft_tokenize
    
    # Record the CLI invocation for reproducibility.
    try:
        command_record = shlex.join(sys.argv)
    except AttributeError:
        command_record = " ".join(sys.argv)

    # Fall back to the configured default model directory when needed.
    if not model_path:
        default_path = utils.get_default_model_path()
        if os.path.exists(default_path):
            model_path = default_path
            log.info(f"Using default model path: {model_path}")
        else:
            log.error("Model path not specified and default path does not exist.")
            log.error(f"Default path checked: {default_path}")
            log.error("Please run 'mq download_mq' or specify '-m <path>' manually.")
            sys.exit(1)

    # Accept either full tokenizer assets or a tokenizer_config-only layout.
    required_files = ["tokenizer.json", "vocab.txt"]
    has_tokenizer = any(os.path.exists(os.path.join(model_path, f)) for f in required_files)
    
    if not has_tokenizer:
        if not os.path.exists(os.path.join(model_path, "tokenizer_config.json")):
            log.error(f"No tokenizer files found in {model_path}.")
            log.error("Please run 'mq download_mq' to download the model.")
            sys.exit(1)

    log.info("Starting Tokenization...")
    log.info(f"  Input: {input_file}")
    log.info(f"  Model Path: {model_path}")
    
    try:
        ft_tokenize.run_tokenization(
            train_file_path=input_file,
            tokenizer_path=model_path,
            output_dir=output_dir,
            num_shards=num_shards,
            num_proc=num_proc,
            label_mapping_str=label_mapping,
            command_record=command_record
        )
    except Exception as e:
        log.error(f"Tokenization failed: {e}")
        sys.exit(1)
