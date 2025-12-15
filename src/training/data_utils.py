"""
Data utilities for IFSR training.

Provides data loading and preprocessing functions for MNLI and other NLI datasets.
"""

import json
from typing import Dict, List, Optional
from datasets import load_dataset
from torch.utils.data import Dataset, DataLoader
import torch


MNLI_INSTRUCTION = (
    "Determine the relationship between the following two sentences as one of: "
    "entailment, neutral, or contradiction."
)


def format_mnli_prompt(premise: str, hypothesis: str) -> str:
    """Format MNLI premise and hypothesis into a prompt."""
    return (
        f"{MNLI_INSTRUCTION}\n"
        f"Premise: {premise}\n"
        f"Hypothesis: {hypothesis}\n"
        f"Answer:"
    )


def load_mnli_data(jsonl_path: str):
    """Load MNLI data from JSONL file."""
    data = load_dataset("json", data_files={"data": jsonl_path})["data"]
    return data


class MNLIDataset(Dataset):
    """MNLI Dataset for PyTorch DataLoader."""
    
    def __init__(self, data, tokenizer, max_length: int = 512):
        self.data = data
        self.tokenizer = tokenizer
        self.max_length = max_length
        
        # Label mapping
        self.label_map = {
            0: "entailment",
            1: "neutral", 
            2: "contradiction"
        }
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        
        premise = item['premise']
        hypothesis = item['hypothesis']
        label = self.label_map[item['label']]
        
        # Construct prompt and answer
        prompt = format_mnli_prompt(premise, hypothesis)
        full_text = prompt + " " + label
        
        return {
            "prompt": prompt,
            "full_text": full_text,
            "label": label,
        }


def create_mnli_dataloader(
    data,
    tokenizer,
    batch_size: int,
    max_length: int = 512,
    shuffle: bool = True,
) -> DataLoader:
    """
    Create MNLI DataLoader with custom collate function.
    
    The collate function:
    - Tokenizes prompts and full texts
    - Uses left padding for decoder-only models
    - Masks prompt tokens in labels (only compute loss on answer)
    """
    
    dataset = MNLIDataset(data, tokenizer, max_length)
    
    def collate_fn(batch):
        prompts = [item["prompt"] for item in batch]
        full_texts = [item["full_text"] for item in batch]
        
        # Tokenize
        prompt_encodings = tokenizer(
            prompts,
            padding="longest",
            max_length=max_length,
            truncation=True,
            return_tensors="pt",
        )
        
        full_encodings = tokenizer(
            full_texts,
            padding="longest",
            max_length=max_length,
            truncation=True,
            return_tensors="pt",
        )
        
        # Create labels: mask prompt tokens with -100
        labels = full_encodings["input_ids"].clone()
        prompt_lengths = (prompt_encodings["attention_mask"].sum(dim=1))
        
        for i, prompt_len in enumerate(prompt_lengths):
            labels[i, :prompt_len] = -100
        
        return {
            "input_ids": full_encodings["input_ids"],
            "attention_mask": full_encodings["attention_mask"],
            "labels": labels,
        }
    
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate_fn,
    )


def prepare_data_split(
    input_file: str,
    train_output: str,
    val_output: str,
    train_ratio: float = 0.95,
    seed: int = 42
):
    """
    Split data into train and validation sets.
    
    Args:
        input_file: Input JSONL file path
        train_output: Output path for training set
        val_output: Output path for validation set
        train_ratio: Ratio of training data (default: 0.95)
        seed: Random seed for shuffling
    """
    import random
    
    # Load data
    data = []
    with open(input_file, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    
    # Shuffle
    random.seed(seed)
    random.shuffle(data)
    
    # Split
    split_point = int(len(data) * train_ratio)
    train_data = data[:split_point]
    val_data = data[split_point:]
    
    # Save
    with open(train_output, 'w', encoding='utf-8') as f:
        for item in train_data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
    
    with open(val_output, 'w', encoding='utf-8') as f:
        for item in val_data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
    
    print(f"Training samples: {len(train_data)}")
    print(f"Validation samples: {len(val_data)}")
