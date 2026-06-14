# MethylQUEEN Toolkit (mq) 🧬

**mq** is the official toolkit for the **MethylQUEEN** model, designed for high-throughput methylation sequencing analysis. It provides a comprehensive workflow for data preprocessing, model fine-tuning, and inference, empowering researchers to leverage MethylQUEEN for cancer detection and methylation pattern analysis.

## Features ✨

- **End-to-End Processing** 🔄: Seamlessly convert raw BAM files into MethylQUEEN-compatible tokenized formats.
- **High Performance** ⚡: Rust-accelerated read assembly and conversion via `pentabase_conv`.
- **Custom Fine-tuning** 🎯: Streamlined pipeline to fine-tune MethylQUEEN on your own datasets using LoRA.
- **Powerful Inference** 🔮: Optimized inference engine supporting both standard and DMR-aware multi-head models.

## Installation 🛠️

### 1. Environment Setup (Conda) 🐍

We strongly recommend using **Conda** to manage the environment to ensure all dependencies are handled correctly. **Python 3.11** or higher is required.

```bash
# Create a new conda environment
conda create -n mq python=3.11 -y

# Activate the environment
conda activate mq
```

### 2. System Prerequisites 📦

Ensure the following tools are installed and available in your $PATH:

- **Rust & Cargo**: Required for compiling the extension.
- **Samtools**: For BAM file manipulation.
- **Bedtools**: For interval intersection.
- **Pigz**: For parallel compression.
- **Awk, Sort, Uniq**: Standard Unix utilities.

### 3. Install mq-tool 📥

Clone the repository and install the package from source:

```bash
git clone https://github.com/YourRepo/MethylQUEEN.git
cd MethylQUEEN
pip install .
```

This command will compile the internal `pentabase_conv` binary and install the `mq` CLI tool.


## Quick Start 🚀

![Workflow Diagram](fig/workflow.jpg)

### 1. Download Model 📥

First, download the pre-trained MethylQUEEN model and tokenizer from HuggingFace.

```bash
mq download_mq
# Models are saved to ~/.mq_tool/model by default
```


### 2. Data Preprocessing 🧹

Convert aligned sequencing reads (BAM) into the binary format required by MethylQUEEN.

**Step 1**: Assemble Reads Filter, convert, and assemble paired-end/single-end reads.

```bash
mq assemble \
  -i sample.bam \
  -o output/sample_assembled \
  -r hg38.fa \
  --threads 10
```

**Step 2**: **Intersect with Regions (DMRs)** Annotate reads with region information (e.g., DMRs).

```bash
mq get_input \
  -i output/sample_assembled.bed.gz \
  -d dmrs.bed \
  -o output/sample_input.bed.gz
```

**Step 3**: **Tokenize** Convert text-based BED data into binary Parquet format for the model.

```bash
mq tokenize \
  -i output/sample_input.bed.gz \
  -o output/sample_tokenized
```

### 3. Inference 🔮

Run the model on tokenized data to generate predictions.

```bash
mq infer \
  -f output/sample_tokenized \
  -m /path/to/finetuned/adapter \
  -o results/ \
  --batch-size 256
```

## Fine-tuning Pipeline ⚙️

Train MethylQUEEN on your custom data using Low-Rank Adaptation (LoRA).

**Step 1**: **Collect Data** 📂 Create a metadata file (no header) with columns: `path/to/bed`, `label`, and `split` (train/test/val).

```bash
# metadata.txt example:
# sample1.bed  cancer  train
# sample2.bed  normal  train
# sample3.bed  cancer  test

mq collect_ftdata -m metadata.txt -o ft_data/
```

**Step 2**: **Tokenize Datasets** 🔢 Tokenize the collected training and validation sets.

```bash
# Tokenize Training Set
mq tokenize -i ft_data/all_train.bed -o ft_data/tokenized_train -l "{'normal':0, 'cancer':1}"

# Tokenize Validation Set
mq tokenize -i ft_data/all_test.bed -o ft_data/tokenized_val -l "{'normal':0, 'cancer':1}"
```

**Step 3**: **Run Fine-tuning** 🏋️

```bash
mq finetune \
  --train_file_path ft_data/tokenized_train \
  --test_file_path ft_data/tokenized_val \
  --output-dir results_ft \
  --total_epochs 10 \
  --batch_size 64
```



## Command Reference 📖

| Command Group | Subcommand | Description |
|---|---|---|
| **Setup** | `download_mq` | Download model weights and tokenizer from HuggingFace. |
| **Pre-process** | `assemble` | Process BAM files into assembled methylation reads. |
| | `get_input` | Intersect assembled reads with DMRs/Regions. |
| | `tokenize` | Convert BED data to Parquet for model input. |
| **Finetune** | `collect_ftdata` | Aggregate and split data from multiple samples for training. |
| | `finetune` | Fine-tune the model using PyTorch/LoRA. |
| **Predict** | `infer` | Run inference on tokenized datasets. |
| | `infer_pipe` | Run inference pipeline. |