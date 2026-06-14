'''
Copyright (c) 2025-12-30 by LiMingyang, YiLab, Peking University.

Author: Li Mingyang (limingyang200101@gmail.com)

Institute: AAIS, Peking University
'''
import os
import sys
import json
import ast
import torch
import numpy as np
import shutil
import matplotlib.pyplot as plt
from pathlib import Path
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Union
import click

# Make local imports work when the script is launched through ``torchrun``.
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    roc_auc_score,
    precision_recall_curve,
    auc,
)
from sklearn.preprocessing import label_binarize

from transformers import (
    AutoTokenizer,
    DataCollatorWithPadding,
    PreTrainedTokenizerFast,
    Trainer,
    TrainingArguments,
    TrainerCallback,
)
from datasets import load_dataset
from peft import LoraConfig, get_peft_model

# Import the vendored Mosaic BERT implementation used by training and inference.
try:
    from lib.mosaic_bert_base.bert_layers import BertForSequenceClassification_multihead, BertForSequenceClassification
    from lib.mosaic_bert_base.configuration_bert import BertConfig as MosaicBertConfig
except ImportError:
    # Allow ``python lib/ft_train.py`` during development.
    from mosaic_bert_base.bert_layers import BertForSequenceClassification_multihead, BertForSequenceClassification
    from mosaic_bert_base.configuration_bert import BertConfig as MosaicBertConfig

def get_parquet_files(folder_path):
    """Return every parquet shard under ``folder_path``."""
    folder = Path(folder_path)
    files = [str(file.resolve()) for file in folder.rglob('*.parquet')]
    return files

def pr_auc_score(y_true, y_score, average="weighted", multi_class="ovr", classes=None):
    """Compute a one-vs-rest PR-AUC summary for multi-class predictions."""
    if classes is None:
        classes = np.unique(y_true)
    y_bin = label_binarize(y_true, classes=classes)
    n_classes = len(classes)
    pr_auc_values = []
    
    for i in range(n_classes):
        if i >= y_score.shape[1]: continue 
        if np.sum(y_bin[:, i]) == 0:
             pr_auc_values.append(0.0)
             continue
        precision, recall, _ = precision_recall_curve(y_bin[:, i], y_score[:, i])
        pr_auc_values.append(auc(recall, precision))

    if average == "micro":
        precision, recall, _ = precision_recall_curve(y_bin.ravel(), y_score.ravel())
        return auc(recall, precision)
    elif average == "macro":
        return np.mean(pr_auc_values)
    elif average == "weighted":
        return np.mean(pr_auc_values)
    else:
        raise ValueError("average must be one of ['micro', 'macro', 'weighted']")

class SaveMetricsAndLabelMapCallback(TrainerCallback):
    """Persist curves and label metadata alongside each training run."""
    def __init__(self, output_dir, label_map_src):
        self.output_dir = output_dir
        self.label_map_src = label_map_src
        self.training_loss = []
        self.eval_loss = []
        self.metrics_history = {k: [] for k in ["eval_accuracy", "eval_f1", "eval_precision", "eval_recall", "eval_roc_auc", "eval_pr_auc"]}
        os.makedirs(output_dir, exist_ok=True)

    def on_log(self, args, state, control, logs=None, **kwargs):
        if 'loss' in logs:
            self.training_loss.append(logs['loss'])
        if 'eval_loss' in logs:
            self.eval_loss.append(logs['eval_loss'])
            for metric in self.metrics_history.keys():
                if metric in logs:
                    self.metrics_history[metric].append(logs[metric])
            
        self.plot_curve(self.training_loss, "Training Loss", "training_loss_curve.png")
        self.plot_curve(self.eval_loss, "Validation Loss", "eval_loss_curve.png")
        self.plot_metrics()

    def on_save(self, args, state, control, **kwargs):
        """
        Copy label metadata into each checkpoint after it is written.
        """
        checkpoint_folder = f"checkpoint-{state.global_step}"
        checkpoint_path = os.path.join(args.output_dir, checkpoint_folder)
        
        if os.path.exists(checkpoint_path) and os.path.exists(self.label_map_src):
            try:
                shutil.copy(self.label_map_src, os.path.join(checkpoint_path, "label_map.txt"))
                # Keep the run-specific config next to each checkpoint for reproducibility.
                config_src = os.path.join(self.output_dir, "config.json")
                if os.path.exists(config_src):
                     shutil.copy(config_src, os.path.join(checkpoint_path, "config.json"))
            except Exception as e:
                print(f"Warning: Failed to copy auxiliary files to checkpoint: {e}")

    def plot_curve(self, data, title, filename):
        if not data: return
        plt.figure(figsize=(10, 5))
        plt.plot(data, label=title)
        plt.xlabel("Steps")
        plt.ylabel("Value")
        plt.title(title)
        plt.legend()
        plt.savefig(os.path.join(self.output_dir, filename))
        plt.close()

    def plot_metrics(self):
        plt.figure(figsize=(12, 6))
        plotted = False
        for metric, values in self.metrics_history.items():
            if values:
                plt.plot(values, label=metric)
                plotted = True
        if plotted:
            plt.xlabel("Epochs")
            plt.ylabel("Metric Value")
            plt.title("Metrics Over Training")
            plt.legend()
            plt.savefig(os.path.join(self.output_dir, "metrics_curves.png"))
        plt.close()

@dataclass
class GenomePosDataCollatorWithPadding(DataCollatorWithPadding):
    """Pad token tensors and derive normalized genomic position features."""
    tokenizer: PreTrainedTokenizerFast
    padding: Union[bool, str] = True
    max_length: Optional[int] = None
    pad_to_multiple_of: Optional[int] = None
    return_tensors: str = "pt"

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, Any]:
        batchpad = super().__call__(features)
        batchpad["start"] = batchpad["start"] / 10000000
        batchpad["end"] = batchpad["end"] / 10000000
        batchpad["genome_pos"] = torch.stack(
            [batchpad["chr"], batchpad["start"], batchpad["end"]], dim=1
        )
        return batchpad

@click.command()
@click.option("--train_file_path", required=True, help="Path to training data directory.")
@click.option("--test_file_path", required=True, help="Path to test data directory.")
@click.option("-m", "--modeldir", required=True, help="Path to pretrained model checkpoint.")
@click.option("-t", "--use_tokenizer", required=True, help="Path to tokenizer.")
@click.option("-o", "--model_output_dir", default="./results_ft", show_default=True, help="Output directory.")
@click.option("-l", "--label_mapping", required=True, help="Dict string for label mapping.")
@click.option("--num_heads", type=int, required=False, help="Base number of heads.")
@click.option("--dmr_path", type=str, required=False, help="Absolute path to DMR file.")
@click.option("-ep", "--total_epochs", default=10, type=float, show_default=True)
@click.option("--lr", default=1e-5, show_default=True)
@click.option("-bsz", "--batch_size", default=64, show_default=True)
@click.option("--save_strategy", default="steps", show_default=True)
@click.option("--save_steps", type=int, default=50000, show_default=True)
@click.option("--eval_steps", type=int, default=500, show_default=True)
@click.option("--eval_delay", type=int, default=0, show_default=True)
@click.option("--resume_from_checkpoint", is_flag=True, show_default=True)
@click.option("--hidden_dropout_prob", default=0.1, show_default=True)
@click.option("--weight_decay", default=1e-5, show_default=True)
@click.option("--warmup_ratio", default=0.1, show_default=True)
@click.option("--metric_for_best_model", default="eval_roc_auc", show_default=True)
def main(
    train_file_path,
    test_file_path,
    modeldir,
    use_tokenizer,
    model_output_dir,
    label_mapping,
    num_heads,
    dmr_path,
    total_epochs,
    lr,
    batch_size,
    save_strategy,
    save_steps,
    eval_steps,
    eval_delay,
    resume_from_checkpoint,
    hidden_dropout_prob,
    weight_decay,
    warmup_ratio,
    metric_for_best_model
):
    """Train a classification or DMR-aware multi-head MQ model with LoRA."""
    # Infer the classifier size directly from the provided label mapping.
    label_to_id = ast.literal_eval(label_mapping)
    unique_labels = set(label_to_id.values())
    num_labels = len(unique_labels)
    print(f"Parsed label_mapping. Inferred num_labels: {num_labels} (Classes: {unique_labels})")

    os.makedirs(model_output_dir, exist_ok=True)
    
    label_map_path = os.path.join(model_output_dir, "label_map.txt")
    with open(label_map_path, "w") as f:
        json.dump(label_to_id, f)

    tokenizer = AutoTokenizer.from_pretrained(use_tokenizer, local_files_only=True)

    print("Reading training data (Parquet)...")
    try:
        files = get_parquet_files(train_file_path)
        if not files: raise FileNotFoundError(f"No parquet files in {train_file_path}")
        train_dataset = load_dataset('parquet', data_files=files, num_proc=32, split='train')
    except Exception as e:
        print(f"Error loading training data: {e}")
        sys.exit(1)

    print("Reading testing data (Parquet)...")
    try:
        files = get_parquet_files(test_file_path)
        if not files: raise FileNotFoundError(f"No parquet files in {test_file_path}")
        val_dataset = load_dataset('parquet', data_files=files, num_proc=32, split='train')
    except Exception as e:
        print(f"Error loading validation data: {e}")
        sys.exit(1)

    train_dataset = train_dataset.with_format("torch")
    val_dataset = val_dataset.with_format("torch")
    
    sample_label = train_dataset[0]['label']
    if isinstance(sample_label, int) or (isinstance(sample_label, torch.Tensor) and sample_label.dtype in [torch.int, torch.long]):
         print("Labels appear to be already mapped (integers). Skipping re-mapping.")
    else:
         print("Labels are not integers. Applying mapping...")
         train_dataset = train_dataset.map(lambda x: {"label": label_to_id[x["label"]]}, num_proc=32)
         val_dataset = val_dataset.map(lambda x: {"label": label_to_id[x["label"]]}, num_proc=32)


    print(f"Loading MosaicBERT model from {modeldir}...")
    
    config = MosaicBertConfig.from_pretrained(
        modeldir, 
        hidden_dropout_prob=hidden_dropout_prob, 
        num_labels=num_labels,
        loss_fn = 'CEloss'
    )
    
    if num_heads is not None:
        # The config stores one extra background head in addition to DMR regions.
        config.num_heads = num_heads + 1
        config.use_dmr = True
        config.dmr_path = dmr_path
        print(f"Using Multihead Model: Set config.num_heads to {config.num_heads}")
        print(f"DMR Path: {config.dmr_path}")
        model_class = BertForSequenceClassification_multihead
    else:
        print("Using Standard Classification Head (BertForSequenceClassification)")
        config.use_dmr = False
        config.dmr_path = None
        model_class = BertForSequenceClassification

    model = model_class.from_pretrained(modeldir, config=config)
    
    # Save the resolved config before training so checkpoints inherit it.
    config.save_pretrained(model_output_dir)

    print("Applying LoRA...")
    peft_config = LoraConfig(
        r=16,
        lora_alpha=16,
        use_rslora=True,
        lora_dropout=hidden_dropout_prob,
        bias="none",
        target_modules=['Wqkv', 'gated_layers', 'wo'],
        modules_to_save=["classifier"],
        task_type='SEQ_CLS'
    )
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    def compute_metrics(pred):
        labels = pred.label_ids
        probas = pred.predictions
        preds = probas.argmax(-1)
        
        average_type = "binary" if num_labels == 2 else "weighted"
        pos_label = 1 if num_labels == 2 else None
        
        precision, recall, f1, _ = precision_recall_fscore_support(
            labels, preds, average=average_type, pos_label=pos_label
        )
        
        try:
            if num_labels == 2:
                roc_auc = roc_auc_score(labels, probas[:, 1])
            else:
                labels_onehot = np.eye(num_labels)[labels]
                roc_auc = roc_auc_score(labels_onehot, probas, multi_class="ovr", average="weighted")
        except ValueError:
            roc_auc = 0.0

        try:
            if num_labels == 2:
                aprecision, arecall, _ = precision_recall_curve(labels, probas[:, 1])
                pr_auc = auc(arecall, aprecision)
            else:
                pr_auc = pr_auc_score(labels, probas, multi_class="ovr", average="weighted")
        except ValueError:
            pr_auc = 0.0

        return {
            "accuracy": accuracy_score(labels, preds),
            "f1": f1,
            "precision": precision,
            "recall": recall,
            "roc_auc": roc_auc,
            "pr_auc": pr_auc,
        }

    data_collator = GenomePosDataCollatorWithPadding(tokenizer=tokenizer)

    training_args = TrainingArguments(
        output_dir=model_output_dir,
        report_to=[], 
        eval_strategy=save_strategy,
        eval_delay=eval_delay,
        save_strategy=save_strategy,
        save_steps=save_steps,
        learning_rate=lr,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        num_train_epochs=total_epochs,
        eval_steps=eval_steps,
        logging_steps=100,
        lr_scheduler_type="warmup_stable_decay",
        warmup_ratio=warmup_ratio,
        lr_scheduler_kwargs={"num_decay_steps": 100000, "num_stable_steps": 4000000},
        weight_decay=weight_decay,
        adam_beta2=0.999,
        adam_epsilon=1e-6,
        metric_for_best_model=metric_for_best_model,
        load_best_model_at_end=True,
        ddp_find_unused_parameters=False,
    )

    callbacks = [SaveMetricsAndLabelMapCallback(output_dir=model_output_dir, label_map_src=label_map_path)]

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        tokenizer=tokenizer,
        compute_metrics=compute_metrics,
        data_collator=data_collator,
        callbacks=callbacks,
    )

    trainer.train(resume_from_checkpoint=resume_from_checkpoint)

if __name__ == "__main__":
    main()
