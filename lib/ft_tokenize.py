'''
Refactored logic for tokenizing feature data.
'''
import os
import ast
import logging
import xopen
import json
from collections import defaultdict
from datasets import Dataset
from transformers import AutoTokenizer

log = logging.getLogger("mq")

def exec_mapping(string):
    """Parse a Python-literal label mapping supplied on the command line."""
    try:
        return ast.literal_eval(string)
    except Exception:
        log.error(f"Invalid label mapping string: {string}")
        raise

def chromosome_to_number(chromosome):
    """Map canonical chromosome names to compact numeric IDs for the model."""
    chromosome_map = {
        "chr1": 1, "chr2": 2, "chr3": 3, "chr4": 4, "chr5": 5,
        "chr6": 6, "chr7": 7, "chr8": 8, "chr9": 9, "chr10": 10,
        "chr11": 11, "chr12": 12, "chr13": 13, "chr14": 14, "chr15": 15,
        "chr16": 16, "chr17": 17, "chr18": 18, "chr19": 19, "chr20": 20,
        "chr21": 21, "chr22": 22, "chrX": 23, "chrY": 24,
    }
    return chromosome_map.get(chromosome, 0)

def run_tokenization(train_file_path, tokenizer_path, output_dir, num_shards, num_proc, label_mapping_str=None, command_record=None):
    """
    Tokenize one feature table and persist it as a parquet dataset.

    The input is expected to follow the BED-like layout produced by
    ``mq get_input`` or ``mq collect_ftdata``.
    """
    log.info(f"Loading tokenizer from: {tokenizer_path}")
    try:
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
    except Exception as e:
        log.error(f"Failed to load tokenizer from {tokenizer_path}. Error: {e}")
        log.error("Please ensure you have run 'mq download_mq' and specified the correct path.")
        raise e

    def tokenize_function(examples, max_length=1024):
        return tokenizer(
            examples["text"],
            truncation=True,
            max_length=max_length,
            return_special_tokens_mask=True,
        )

    log.info(f"Reading data from: {train_file_path}")
    
    data_store = defaultdict(list)
    
    # Base columns match the output of ``mq get_input``.
    base_col_names = [
        'chr_dmr', 'start_dmr', 'end_dmr', 'head_indices', 'dmrdir',
        'chr', 'start', 'end', 'name', 'flag', 'dot', 'text', 'insert_size'
    ]
    extra_col_names = ['label', 'sample']

    try:
        with xopen.xopen(train_file_path, "r") as file:
            for i, line in enumerate(file):
                line = line.strip()
                if not line: continue
                parts = line.split("\t")
                
                if len(parts) < 13:
                    continue

                try:
                    data_store['chr_dmr'].append(parts[0])
                    data_store['dmrdir'].append(parts[4])
                    data_store['name'].append(parts[8])
                    data_store['flag'].append(parts[9])
                    data_store['dot'].append(parts[10])
                    data_store['text'].append(parts[11])

                    data_store['start_dmr'].append(int(parts[1]))
                    data_store['end_dmr'].append(int(parts[2]))
                    data_store['head_indices'].append(int(parts[3]))
                    data_store['start'].append(int(parts[6]))
                    data_store['end'].append(int(parts[7]))
                    
                    # Insert size may be encoded as either an integer or float-like string.
                    try:
                        data_store['insert_size'].append(int(float(parts[12])))
                    except ValueError:
                        data_store['insert_size'].append(0)

                    # The model consumes chromosome IDs as integers instead of strings.
                    data_store['chr'].append(chromosome_to_number(parts[5]))

                    if len(parts) >= 15:
                        data_store['label'].append(parts[13])
                        data_store['sample'].append(parts[14])
                    elif 'label' in data_store: 
                        pass

                except ValueError:
                    continue
                
                if (i + 1) % 100000 == 0:
                    log.info(f"  Processed {i + 1} lines...")

    except Exception as e:
        log.error(f"Error reading data file: {e}")
        raise e

    if not data_store['text']:
        log.warning("No valid data found in input file.")
        return

    log.info(f"Constructing Dataset object with {len(data_store['text'])} samples...")
    hf_dataset = Dataset.from_dict(data_store)

    if 'label' in hf_dataset.column_names and label_mapping_str:
        log.info(f"Mapping labels using: {label_mapping_str}")
        try:
            label_to_id = exec_mapping(label_mapping_str)
            hf_dataset = hf_dataset.map(
                lambda examples: {"label": label_to_id.get(examples["label"], -1)},
                num_proc=num_proc,
                desc="Mapping Labels"
            )
            
            if not os.path.exists(output_dir):
                os.makedirs(output_dir, exist_ok=True)
            with open(os.path.join(output_dir, "label_mapping.txt"), "w") as f:
                f.write(label_mapping_str + "\n")
            with open(os.path.join(output_dir, "label_mapping.json"), "w") as f:
                json.dump(label_to_id, f, indent=4)
                
        except Exception as e:
            log.error(f"Label mapping failed: {e}")
            raise e
    else:
        log.info("Skipping label mapping (no label column or no mapping provided).")

    log.info("Tokenizing...")
    hf_dataset = hf_dataset.map(
        tokenize_function, 
        batched=True, 
        num_proc=num_proc,
        desc="Tokenizing"
    )

    log.info(f"Saving tokenized dataset to Parquet in: {output_dir}")
    if not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)
    
    # Store the original CLI invocation next to the tokenized shards.
    if command_record:
        try:
            with open(os.path.join(output_dir, "run.sh"), "w") as f:
                f.write("#!/bin/bash\n")
                f.write(command_record + "\n")
        except Exception as e:
            log.warning(f"Failed to save run command: {e}")

    try:
        if num_shards <= 1:
            out_file = os.path.join(output_dir, "data-00000-of-00001.parquet")
            hf_dataset.to_parquet(out_file)
        else:
            for i in range(num_shards):
                shard = hf_dataset.shard(num_shards=num_shards, index=i)
                out_file = os.path.join(output_dir, f"data-{i:05d}-of-{num_shards:05d}.parquet")
                shard.to_parquet(out_file)
                log.info(f"  Saved shard {i+1}/{num_shards}: {out_file}")
                
        log.info("Tokenization Done (Parquet format).")
    except Exception as e:
        log.error(f"Failed to save parquet files: {e}")
        raise e
