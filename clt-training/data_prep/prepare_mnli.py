#!/usr/bin/env python3
"""
准备MNLI数据用于CLT训练

将MNLI原始数据转换为HuggingFace Dataset格式，供sparsify训练使用。
"""

import argparse
import json
from pathlib import Path
from datasets import Dataset, DatasetDict


def format_mnli_prompt(premise: str, hypothesis: str, label: int) -> str:
    """
    格式化MNLI样本为训练文本
    
    Args:
        premise: 前提
        hypothesis: 假设
        label: 标签 (0: entailment, 1: neutral, 2: contradiction)
    
    Returns:
        formatted_text: 格式化的文本
    """
    label_map = {
        0: "entailment",
        1: "neutral",
        2: "contradiction"
    }
    
    instruction = (
        "Determine the relationship between the following two sentences "
        "as one of: entailment, neutral, or contradiction."
    )
    
    text = (
        f"{instruction}\n"
        f"Premise: {premise}\n"
        f"Hypothesis: {hypothesis}\n"
        f"Answer: {label_map[label]}"
    )
    
    return text


def load_jsonl(path: str):
    """加载JSONL文件"""
    data = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    return data


def prepare_dataset(input_dir: str, output_dir: str, max_samples: int = None):
    """
    准备MNLI数据集用于CLT训练
    
    Args:
        input_dir: 输入目录，包含train.jsonl等文件
        output_dir: 输出目录
        max_samples: 最大样本数（用于测试）
    """
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("=" * 60)
    print("准备MNLI数据用于CLT训练")
    print("=" * 60)
    
    # 加载训练数据
    train_file = input_dir / "train.jsonl"
    if not train_file.exists():
        raise FileNotFoundError(f"训练文件不存在: {train_file}")
    
    print(f"\n[1/3] 加载训练数据: {train_file}")
    train_data = load_jsonl(train_file)
    print(f"  加载了 {len(train_data)} 个样本")
    
    if max_samples:
        train_data = train_data[:max_samples]
        print(f"  限制为 {max_samples} 个样本（测试模式）")
    
    # 格式化数据
    print("\n[2/3] 格式化数据...")
    formatted_data = []
    for item in train_data:
        text = format_mnli_prompt(
            item['premise'],
            item['hypothesis'],
            item['label']
        )
        formatted_data.append({"text": text})
    
    print(f"  格式化完成: {len(formatted_data)} 个样本")
    
    # 创建HuggingFace Dataset
    print("\n[3/3] 创建HuggingFace Dataset...")
    dataset = Dataset.from_list(formatted_data)
    
    # 保存
    dataset_dict = DatasetDict({"train": dataset})
    output_path = output_dir / "dataset"
    dataset_dict.save_to_disk(str(output_path))
    
    print(f"  ✓ 数据集已保存到: {output_path}")
    
    # 保存配置
    config = {
        "source": str(input_dir),
        "num_samples": len(formatted_data),
        "format": "MNLI prompt-answer",
        "instruction": "Determine the relationship...",
    }
    
    config_path = output_dir / "config.json"
    with open(config_path, 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    
    print(f"  ✓ 配置已保存到: {config_path}")
    
    # 打印示例
    print("\n" + "=" * 60)
    print("数据样本预览:")
    print("=" * 60)
    print(formatted_data[0]["text"])
    print("=" * 60)
    
    print("\n✅ 数据准备完成！")
    print(f"\n下一步:")
    print(f"  python -m clt-training.sparsify \\")
    print(f"    --dataset {output_path} \\")
    print(f"    --model google/gemma-2-2b \\")
    print(f"    ...")


def main():
    parser = argparse.ArgumentParser(
        description="准备MNLI数据用于CLT训练"
    )
    parser.add_argument(
        "--input_dir",
        type=str,
        required=True,
        help="输入目录，包含train.jsonl等文件"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="输出目录"
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="最大样本数（用于测试）"
    )
    
    args = parser.parse_args()
    
    prepare_dataset(
        args.input_dir,
        args.output_dir,
        args.max_samples
    )


if __name__ == "__main__":
    main()
