'''
Refactored inference logic.
Adapted from 3.1.final_testres_adddmr_timely_write_new.py
'''
import os
import sys
import re
import ast
import json
from concurrent.futures import ThreadPoolExecutor
import torch
import torch.nn.functional as F
import polars as pl
import logging
import pyarrow.parquet as pq
from tqdm import tqdm
from torch.utils.data import DataLoader
from torch.nn.utils.rnn import pad_sequence
from datasets import load_dataset
from peft import PeftModel
from pathlib import Path

# Ensure we can import from local lib
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir) # mq_tool root
sys.path.append(parent_dir)

try:
    from lib.mosaic_bert_base.bert_layers import BertForSequenceClassification_multihead, BertForSequenceClassification
    from lib.mosaic_bert_base.configuration_bert import BertConfig as MosaicBertConfig
except ImportError:
    from mosaic_bert_base.bert_layers import BertForSequenceClassification_multihead, BertForSequenceClassification
    from mosaic_bert_base.configuration_bert import BertConfig as MosaicBertConfig

log = logging.getLogger("mq")

PARQUET_COMPRESSION = "zstd"
MAX_PENDING_BATCH_MULTIPLIER = 2


def build_result_frame(outdict_snapshot, header_cols):
    df = pl.from_dict(outdict_snapshot)
    df = df.with_columns(
        pl.col('text').str.count_matches("CG").alias("count_cg"),
        pl.col('text').str.count_matches("M").alias("count_total_m"),
        pl.col('text').str.len_chars().alias("total_length")
    )

    df = df.with_columns(
        (pl.col("count_cg") + pl.col("count_total_m")).alias("total_count")
    )

    return df.with_columns(
        pl.when(pl.col("total_length") > 0)
        .then(pl.col("total_count") / pl.col("total_length"))
        .otherwise(0.0).alias("mTratio"),
        pl.col("total_count").alias("mTcount"),
        pl.when(pl.col("total_count") >= 5)
        .then(pl.col("count_total_m") / pl.col("total_count"))
        .otherwise(float('NaN')).alias("alphacov5"),
        pl.when(pl.col("total_count") >= 1)
        .then(pl.col("count_total_m") / pl.col("total_count"))
        .otherwise(float('NaN')).alias("alphacov1")
    ).drop(["count_cg", "count_total_m", "total_length", "total_count"]).select(header_cols)


def build_empty_result_frame(header_cols):
    schema = {}
    for column in header_cols:
        if column in {"label", "chr", "text", "name", "flag", "sample"}:
            schema[column] = pl.String
        elif column in {"start", "end", "domain", "insert_size", "head_indices"}:
            schema[column] = pl.Int64
        else:
            schema[column] = pl.Float64
    return pl.DataFrame(schema=schema)


class IncrementalParquetSink:
    def __init__(self, output_path, header_cols):
        self.output_path = Path(output_path)
        self.temp_output_path = self.output_path.with_suffix(".tmp.parquet")
        self.header_cols = header_cols
        self.writer = None

        if self.temp_output_path.exists():
            self.temp_output_path.unlink()

    def append_batch(self, outdict_snapshot):
        batch_table = build_result_frame(outdict_snapshot, self.header_cols).to_arrow()
        if self.writer is None:
            self.writer = pq.ParquetWriter(
                str(self.temp_output_path),
                batch_table.schema,
                compression=PARQUET_COMPRESSION,
            )
        self.writer.write_table(batch_table)

    def finalize(self):
        if self.writer is None:
            build_empty_result_frame(self.header_cols).write_parquet(
                str(self.temp_output_path),
                compression=PARQUET_COMPRESSION,
            )
        else:
            self.writer.close()
            self.writer = None

        os.replace(self.temp_output_path, self.output_path)

    def cleanup(self):
        if self.writer is not None:
            self.writer.close()
            self.writer = None

        if self.temp_output_path.exists():
            self.temp_output_path.unlink()


def get_parquet_files(folder_path):
    """Helper to find all parquet files in a directory."""
    folder = Path(folder_path)
    files = [str(file.resolve()) for file in folder.rglob('*.parquet')]
    return files

def calculate_ratio(s: str) -> float:
    if not s: return 0.0
    count_mg = s.count("MG")
    count_cg = s.count("CG")
    count_m_not_g = len(re.findall(r'M(?!G)', s))
    total_count = count_mg + count_cg + count_m_not_g
    total_length = len(s)
    return total_count / total_length if total_length > 0 else 0.0

def calculate_count(s: str) -> int:
    if not s: return 0
    count_mg = s.count("MG")
    count_cg = s.count("CG")
    count_m_not_g = len(re.findall(r'M(?!G)', s))
    return count_mg + count_cg + count_m_not_g

def calculate_alpha(s: str, cutnum: int = 1) -> float:
    if not s: return float('NaN')
    count_mg = s.count("MG")
    count_cg = s.count("CG")
    count_m_not_g = len(re.findall(r'M(?!G)', s))
    total_count = count_mg + count_cg + count_m_not_g
    # (MG + M_not_G) / Total_Methyl_Sites
    return (count_mg + count_m_not_g) / total_count if total_count >= cutnum else float('NaN')

def collate_fn(batch):
    # Padding value 3 is used as per original script
    input_ids_padded = pad_sequence([torch.tensor(item['input_ids']) for item in batch], batch_first=True, padding_value=3)
    attention_mask_padded = pad_sequence([torch.tensor(item['attention_mask']) for item in batch], batch_first=True, padding_value=0)
    token_type_ids_padded = pad_sequence([torch.tensor(item['token_type_ids']) for item in batch], batch_first=True, padding_value=0)
    
    result = {
        'chr': [item['chr'] for item in batch],
        'start': [item['start'] for item in batch],
        'end': [item['end'] for item in batch],
        'name': [item['name'] for item in batch],
        'flag': [item['flag'] for item in batch],
        'insert_size': [item['insert_size'] for item in batch],
        'head_indices': [int(item['head_indices']) for item in batch], 
        'input_ids': input_ids_padded,
        'attention_mask': attention_mask_padded,
        'token_type_ids': token_type_ids_padded,
        'text': [item['text'] for item in batch],
    }
    
    # Optional columns
    if 'domain' in batch[0]:
        result['domain'] = [item['domain'] for item in batch]
    else:
        result['domain'] = [0] * len(batch)

    if 'label' in batch[0] and batch[0]['label'] is not None:
        result['label'] = [item['label'] for item in batch] # Keep as raw value (int or str)
    
    if 'sample' in batch[0]:
        result['sample'] = [item['sample'] for item in batch]

    return result

def run_inference(file_path, modeldir, base_model_path, num_heads, output_dir, batch_size=256, num_workers=4):
    """
    Main inference logic.
    """
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    log.info(f"Using device: {device}")

    # 1. Infer num_labels from modeldir/label_map.txt
    label_map_file = os.path.join(modeldir, "label_map.txt")
    if not os.path.exists(label_map_file):
        log.error(f"label_map.txt not found in {modeldir}. Cannot infer num_labels.")
        raise FileNotFoundError("label_map.txt missing")
    
    try:
        with open(label_map_file, 'r') as f:
            label_to_id = json.load(f)
            if isinstance(label_to_id, dict):
                num_labels = len(set(label_to_id.values()))
            else:
                log.error("Invalid format in label_map.txt")
                raise ValueError
    except Exception as e:
        log.error(f"Failed to parse label_map.txt: {e}")
        raise e

    log.info(f"Inferred num_labels: {num_labels}")

    # 2. Load Config & Models
    log.info(f"Loading Base Model from: {base_model_path}")
    try:
        # Load config from fine-tuned path (adapter path)
        config_path = modeldir if os.path.exists(os.path.join(modeldir, "config.json")) else base_model_path
        config = MosaicBertConfig.from_pretrained(config_path, num_labels=num_labels)
        
        # --- Check DMR Consistency ---
        # Determine train mode from config
        train_mode_dmr = getattr(config, 'use_dmr', False)
        # Handle legacy or fallback: if num_heads > 0 and use_dmr not set, usually implied DMR.
        if not hasattr(config, 'use_dmr') and hasattr(config, 'num_heads') and config.num_heads is not None:
             # Just a heuristic, but stick to explicit flag if possible.
             pass

        user_provided_dmr = num_heads is not None

        if train_mode_dmr:
            if not user_provided_dmr:
                train_dmr_path = getattr(config, 'dmr_path', 'Unknown')
                log.error(f"Model was trained with DMR ({train_dmr_path}).")
                log.error("You MUST provide --dmr <bed_file> during inference.")
                raise ValueError("Missing DMR file for Multi-head model.")
            
            # Check consistency (Line count)
            expected_heads = config.num_heads # This is lines + 1
            provided_heads = num_heads + 1
            if expected_heads != provided_heads:
                log.error(f"DMR Mismatch! Train num_heads: {expected_heads} (lines+1). Infer num_heads: {provided_heads} (lines+1).")
                log.error(f"Train DMR: {getattr(config, 'dmr_path', 'Unknown')}")
                raise ValueError("DMR line count mismatch.")
            
            log.info(f"DMR Validation Passed. using Multi-head model (num_heads={config.num_heads})")
            model_class = BertForSequenceClassification_multihead
            
        else:
            if user_provided_dmr:
                log.error("Model was trained WITHOUT DMR (Standard mode).")
                log.error("You provided --dmr, which is not allowed for this model.")
                raise ValueError("Unexpected DMR file for Standard model.")
            
            log.info("Standard Mode Validation Passed. Using Standard classification model.")
            model_class = BertForSequenceClassification

        # Load Base Model with Config
        model = model_class.from_pretrained(
            base_model_path, 
            config=config
        )
    except Exception as e:
        log.error(f"Failed to load base model or validate config: {e}")
        raise e
    
    log.info(f"Loading LoRA adapters from: {modeldir}")
    try:
        custom_model = PeftModel.from_pretrained(model, model_id=modeldir)
        custom_model = custom_model.merge_and_unload()
        custom_model.to(device)
        custom_model.eval()
    except Exception as e:
        log.error(f"Failed to load LoRA adapters: {e}")
        raise e

    # if hasattr(torch, 'compile'):
            # log.info("Compiling model with torch.compile...")
            # custom_model = torch.compile(custom_model, mode="reduce-overhead")

    # 3. Load Data
    log.info(f"Loading dataset from: {file_path}")
    try:
        files = get_parquet_files(file_path)
        if not files:
            if os.path.isdir(file_path):
                 dataset = load_dataset('arrow', data_dir=file_path, split='train')
            else:
                 raise FileNotFoundError(f"No parquet files found in {file_path}")
        else:
            dataset = load_dataset('parquet', data_files=files, split='train')
    except Exception as e:
        log.error(f"Error loading dataset: {e}")
        try:
            from datasets import load_from_disk
            dataset = load_from_disk(file_path)
        except:
            raise e

    # Check for columns
    has_label = 'label' in dataset.column_names
    has_sample = 'sample' in dataset.column_names
    
    log.info(f"Dataset columns: {dataset.column_names}")
    log.info(f"Has Label: {has_label}, Has Sample: {has_sample}")

    dataloader = DataLoader(dataset, batch_size=batch_size, collate_fn=collate_fn, num_workers=num_workers, pin_memory=True, prefetch_factor=2 if num_workers > 0 else None)

    # 4. Inference Loop
    if not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)
    
    output_path = Path(output_dir) / "test_res.parquet"
    log.info(f"Starting inference. Output -> {output_path}")

    # Prepare Header
    header_cols = [
        'label', 'chr', 'start', 'end', 'text', 'domain', 'name', 'flag', 'insert_size', 'head_indices'
    ]
    if has_sample:
        header_cols.append('sample')
    
    for i in range(num_labels):
        header_cols.append(f'prob_class_{i}')
    
    header_cols.extend(['mTratio', 'mTcount', 'alphacov5', 'alphacov1'])

    sink = IncrementalParquetSink(output_path, header_cols)
    postprocess_workers = 1
    max_pending_batches = max(2, postprocess_workers * MAX_PENDING_BATCH_MULTIPLIER)
    pending_futures = []

    log.info(
        "CPU post-processing append workers=%s, max_pending_batches=%s",
        postprocess_workers,
        max_pending_batches,
    )

    try:
        with ThreadPoolExecutor(max_workers=postprocess_workers) as executor:
            with torch.no_grad():
                for batch in tqdm(dataloader, desc="Inference"):
                    # Reset outdict for each batch
                    outdict = {
                        'label': [], 'chr': [], 'start': [], 'end': [],
                        'text': [], 'name': [], 'flag': [],
                        'insert_size': [], 'head_indices': [], 'domain': []
                    }
                    if has_sample:
                        outdict['sample'] = []

                    for i in range(num_labels):
                        outdict[f'prob_class_{i}'] = []

                    # 1. Forward Pass
                    input_ids = batch['input_ids'].to(device).squeeze(1)
                    attention_mask = batch['attention_mask'].to(device).squeeze(1)
                    token_type_ids = batch['token_type_ids'].to(device).squeeze(1)

                    inputs = {
                        'input_ids': input_ids,
                        'attention_mask': attention_mask,
                        'token_type_ids': token_type_ids
                    }

                    if train_mode_dmr:
                        head_indices = torch.tensor(batch['head_indices']).to(device)
                        inputs['head_indices'] = head_indices

                    outputs = custom_model(**inputs)

                    logits = outputs.logits
                    probs = F.softmax(logits, dim=-1)
                    probabilities_list = probs.cpu().numpy()

                    # 2. Collect Batch Data
                    outdict['text'].extend(batch['text'])
                    outdict['chr'].extend(batch['chr'])
                    outdict['start'].extend(batch['start'])
                    outdict['end'].extend(batch['end'])
                    outdict['head_indices'].extend(batch['head_indices'])
                    outdict['name'].extend(batch['name'])
                    outdict['flag'].extend(batch['flag'])
                    outdict['insert_size'].extend(batch['insert_size'])
                    outdict['domain'].extend(batch['domain'])

                    if has_label:
                        lbls = batch['label']
                        if isinstance(lbls[0], torch.Tensor):
                            outdict['label'].extend([l.item() for l in lbls])
                        else:
                            outdict['label'].extend(lbls)
                    else:
                        outdict['label'].extend(['-'] * len(batch['text']))

                    if has_sample:
                        outdict['sample'].extend(batch['sample'])

                    for i in range(num_labels):
                        outdict[f'prob_class_{i}'].extend(probabilities_list[:, i])

                    pending_futures.append(
                        executor.submit(sink.append_batch, outdict.copy())
                    )

                    if len(pending_futures) >= max_pending_batches:
                        pending_futures.pop(0).result()

            for future in pending_futures:
                future.result()

        sink.finalize()
    except Exception:
        sink.cleanup()
        raise

    log.info("Inference completed successfully.")
