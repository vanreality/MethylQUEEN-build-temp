'''
Copyright (c) 2025-02-23 by LiMingyang, YiLab, Peking University.
Author: Li Mingyang
'''
import os
import sys
import logging
import subprocess
import json
import shutil
import shlex

# Prefer rich-click formatting when the optional dependency is available.
try:
    import rich_click as click
except ImportError:
    import click

from lib import utils

log = logging.getLogger("mq")

@click.command(name="finetune")
@click.option("--train_file_path", required=True, type=click.Path(exists=True), help="Path to tokenized training dataset directory.")
@click.option("--test_file_path", required=True, type=click.Path(exists=True), help="Path to tokenized validation dataset directory.")
@click.option("-m", "--modeldir", required=False, type=click.Path(exists=True), help=f"Path to pretrained model. Default: {utils.get_default_model_path()}")
@click.option("-t", "--use_tokenizer", required=False, type=click.Path(exists=True), help=f"Path to tokenizer. Default: same as modeldir")
@click.option("--dmr", required=False, type=click.Path(exists=True), help="DMR BED file. If provided, num_heads is calculated from this file. If NOT provided, standard classification is used.")
@click.option("-o", "--output-dir", default="./results_ft", show_default=True, help="Output directory for trained model.")
@click.option("--gpu_num", default=-1, show_default=True, help="Number of GPUs to use. -1 for all available.")
# Training hyperparameters.
@click.option("-ep", "--total_epochs", default=10, type=float, show_default=True, help="Total training epochs.")
@click.option("-bsz", "--batch_size", default=64, show_default=True, help="Training batch size per device.")
@click.option("--lr", default=1e-5, show_default=True, help="Learning rate.")
@click.option("--save_strategy", default="steps", show_default=True, help="Strategy to save checkpoints (steps/epoch).")
@click.option("--save_steps", type=int, default=50000, show_default=True, help="Save checkpoint every X steps.")
@click.option("--eval_steps", type=int, default=500, show_default=True, help="Evaluate every X steps.")
@click.option("--eval_delay", type=int, default=0, show_default=True, help="Number of steps to delay before first evaluation.")
@click.option("--hidden_dropout_prob", default=0.1, show_default=True, help="Dropout probability for hidden layers.")
@click.option("--weight_decay", default=1e-5, show_default=True, help="Weight decay for optimizer.")
@click.option("--warmup_ratio", default=0.1, show_default=True, help="Ratio of total steps for warmup.")
@click.option("--metric_for_best_model", default="eval_roc_auc", show_default=True, help="Metric to use for finding best model.")
def finetune_cmd(
    train_file_path, 
    test_file_path, 
    modeldir, 
    use_tokenizer, 
    dmr, 
    output_dir, 
    gpu_num,
    total_epochs,
    batch_size,
    lr,
    save_strategy,
    save_steps,
    eval_steps,
    eval_delay,
    hidden_dropout_prob,
    weight_decay,
    warmup_ratio,
    metric_for_best_model
):
    """Launch distributed fine-tuning with ``torchrun``."""
    # Import torch lazily so ``mq --help`` stays responsive.
    import torch

    # Resolve model and tokenizer locations before building the torchrun command.
    if not modeldir:
        default_path = utils.get_default_model_path()
        if os.path.exists(default_path):
            modeldir = default_path
        else:
            log.error("Model path not specified and default path does not exist.")
            sys.exit(1)
            
    if not use_tokenizer:
        use_tokenizer = modeldir

    # Fine-tuning currently requires at least one CUDA device.
    if not torch.cuda.is_available():
        log.error("No GPU detected via torch.cuda.is_available(). GPU is required for finetuning.")
        sys.exit(1)
        
    available_gpus = torch.cuda.device_count()
    if gpu_num == -1:
        nproc = available_gpus
    else:
        if gpu_num > available_gpus:
            log.error(f"Requested {gpu_num} GPUs, but only {available_gpus} are available.")
            sys.exit(1)
        nproc = gpu_num
    
    log.info(f"Using {nproc} GPU(s).")

    # Derive the multi-head count from the DMR BED when provided.
    num_heads = None
    dmr_abs_path = None
    if dmr:
        dmr_abs_path = os.path.abspath(dmr)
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

    # Training and validation tokenized datasets must share the same label map.
    label_map_file = os.path.join(train_file_path, "label_mapping.txt")
    label_map_val_file = os.path.join(test_file_path, "label_mapping.txt")
    
    if not os.path.exists(label_map_file):
        log.error(f"Label mapping file not found in {train_file_path}. Was it generated by tokenize_ftdata?")
        sys.exit(1)

    with open(label_map_file, 'r') as f:
        train_map_str = f.read().strip()
    
    if os.path.exists(label_map_val_file):
        with open(label_map_val_file, 'r') as f:
            val_map_str = f.read().strip()
        if train_map_str != val_map_str:
            log.error("Label mapping mismatch between Training set and Validation set!")
            log.error(f"Train: {train_map_str}")
            log.error(f"Val  : {val_map_str}")
            sys.exit(1)
    else:
        log.warning("Label mapping file missing in validation set. Assuming it matches training set.")

    # Reuse checkpoints automatically when the output directory already contains them.
    if not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)

    resume_flag = []
    if os.path.exists(output_dir) and os.listdir(output_dir):
        checkpoints = [d for d in os.listdir(output_dir) if d.startswith("checkpoint-")]
        if checkpoints:
            log.warning(f"Output directory '{output_dir}' already exists and contains checkpoints.")
            log.warning("Auto-enabling --resume_from_checkpoint.")
            resume_flag = ["--resume_from_checkpoint"]
        else:
             log.info(f"Output directory '{output_dir}' exists but no checkpoints found. Starting fresh.")

    # Build the torchrun invocation once all paths and metadata are known.
    current_dir = os.path.dirname(os.path.abspath(__file__))
    mq_root = os.path.dirname(current_dir)
    script_path = os.path.join(mq_root, "lib", "ft_train.py")
    
    if not os.path.exists(script_path):
        log.error(f"Training script not found at {script_path}")
        sys.exit(1)
    
    # Save a reproducible training entrypoint alongside the outputs.
    try:
        shutil.copy(script_path, os.path.join(output_dir, "ft_train_script_backup.py"))

        cmd_list = [
            "torchrun",
            "--nproc_per_node", str(nproc),
            "ft_train_script_backup.py",
            "--train_file_path", train_file_path,
            "--test_file_path", test_file_path,
            "--modeldir", modeldir,
            "--use_tokenizer", use_tokenizer,
            "--model_output_dir", ".",
            "--label_mapping", f"'{train_map_str}'",
            "--total_epochs", str(total_epochs),
            "--batch_size", str(batch_size),
            "--lr", str(lr),
            "--save_strategy", save_strategy,
            "--save_steps", str(save_steps),
            "--eval_steps", str(eval_steps),
            "--eval_delay", str(eval_delay),
            "--hidden_dropout_prob", str(hidden_dropout_prob),
            "--weight_decay", str(weight_decay),
            "--warmup_ratio", str(warmup_ratio),
            "--metric_for_best_model", metric_for_best_model
        ]
        
        if num_heads is not None:
             cmd_list.extend(["--num_heads", str(num_heads)])
             cmd_list.extend(["--dmr_path", dmr_abs_path])
             
        cmd_list.extend(resume_flag)
        
        with open(os.path.join(output_dir, "run.sh"), "w") as f:
            f.write("#!/bin/bash\n")
            f.write(f"# Generated by mq finetune\n")
            f.write(" ".join(cmd_list) + "\n")
        
        os.chmod(os.path.join(output_dir, "run.sh"), 0o755)
        
    except Exception as e:
        log.warning(f"Failed to save backup script or run.sh: {e}")

    # Execute the real training script from the repository.
    cmd = [
        "torchrun",
        "--nproc_per_node", str(nproc),
        script_path,
        "--train_file_path", train_file_path,
        "--test_file_path", test_file_path,
        "--modeldir", modeldir,
        "--use_tokenizer", use_tokenizer,
        "--model_output_dir", output_dir,
        "--label_mapping", train_map_str,
        "--total_epochs", str(total_epochs),
        "--batch_size", str(batch_size),
        "--lr", str(lr),
        "--save_strategy", save_strategy,
        "--save_steps", str(save_steps),
        "--eval_steps", str(eval_steps),
        "--eval_delay", str(eval_delay),
        "--hidden_dropout_prob", str(hidden_dropout_prob),
        "--weight_decay", str(weight_decay),
        "--warmup_ratio", str(warmup_ratio),
        "--metric_for_best_model", metric_for_best_model
    ]
    
    if num_heads is not None:
        cmd.extend(["--num_heads", str(num_heads)])
        cmd.extend(["--dmr_path", dmr_abs_path])
        
    cmd.extend(resume_flag)
    
    log.info(f"Executing: {' '.join(cmd)}")
    
    try:
        subprocess.run(cmd, check=True)
        log.info("Finetuning finished successfully.")
    except subprocess.CalledProcessError as e:
        log.error(f"Training failed with exit code {e.returncode}")
        sys.exit(1)
