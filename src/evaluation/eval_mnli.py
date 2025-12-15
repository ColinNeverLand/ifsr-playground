#!/usr/bin/env python
import argparse
import os
from typing import Literal

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer


MNLI_ROOT = "/data/xhl/Interpretable Feature-Space Regularization/mnli_dataset"
INSTRUCTION = (
    "Determine the relationship between the following two sentences as one of: "
    "entailment, neutral, or contradiction."
)


def build_prompt(premise: str, hypothesis: str) -> str:
    return (
        f"{INSTRUCTION}\n"
        f"Premise: {premise}\n"
        f"Hypothesis: {hypothesis}\n"
        f"Answer:"
    )


def load_mnli(split: Literal["matched", "mismatched"]):
    if split == "matched":
        path = os.path.join(MNLI_ROOT, "validation_matched.jsonl")
    else:
        path = os.path.join(MNLI_ROOT, "validation_mismatched.jsonl")

    ds = load_dataset("json", data_files={"val": path})["val"]
    # 假设字段为 premise/hypothesis/label（0:entailment, 1:neutral, 2:contradiction）
    return ds


def parse_label_from_text(text: str) -> int | None:
    """从生成文本中解析出 0/1/2 标签。"""
    t = text.lower()
    # 按照最明确的关键词匹配
    if "entailment" in t:
        return 0
    if "contradiction" in t:
        return 2
    if "neutral" in t:
        return 1
    # 有时模型会输出单词的变体/句子，我们可以稍微宽松一点再加规则
    if "entails" in t or "entailed" in t:
        return 0
    if "contradict" in t or "inconsistent" in t:
        return 2
    if "not sure" in t or "could be true or false" in t:
        return 1
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model_name_or_path",
        type=str,
        required=True,
        help="基座模型路径（例如 'google/gemma-2-2b' 或 SFT 输出目录）",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="matched",
        choices=["matched", "mismatched"],
        help="使用哪个 MNLI 验证集：matched 或 mismatched",
    )
    parser.add_argument(
        "--max_examples",
        type=int,
        default=None,
        help="最多评估多少条样本（默认全量）",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=4,
        help="生成时的 batch size（注意显存）",
    )
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading model '{args.model_name_or_path}' on {device} ...")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map={"": device},
    )
    # Gemma 没有 pad token，通常把 pad 设置成 eos
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.use_cache = False

    ds = load_mnli(args.split)
    if args.max_examples is not None:
        ds = ds.select(range(min(args.max_examples, len(ds))))

    print(f"Evaluating on {len(ds)} examples ({args.split}) ...")

    correct = 0
    total = 0
    skipped = 0

    def chunks(iterable, n):
        for i in range(0, len(iterable), n):
            yield iterable[i : i + n]

    for batch_indices in chunks(list(range(len(ds))), args.batch_size):
        batch = ds.select(batch_indices)
        prompts = [
            build_prompt(premise, hypothesis)
            for premise, hypothesis in zip(batch["premise"], batch["hypothesis"])
        ]
        labels = batch["label"]  # 0/1/2

        inputs = tokenizer(
            prompts,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        ).to(device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=8,
                do_sample=False,
                temperature=0.0,
                top_p=1.0,
            )

        for i, out_ids in enumerate(outputs):
            prompt_len = inputs["input_ids"][i].shape[0]
            gen_ids = out_ids[prompt_len:]
            gen_text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            pred = parse_label_from_text(gen_text)

            true_label = int(labels[i])
            total += 1
            if pred is None:
                skipped += 1
            elif pred == true_label:
                correct += 1

        if total % 100 == 0:
            acc = correct / total if total > 0 else 0.0
            print(f"Processed {total} examples, acc={acc:.4f}, skipped={skipped}")

    acc = correct / total if total > 0 else 0.0
    print("====================================")
    print(f"Model      : {args.model_name_or_path}")
    print(f"Split      : {args.split}")
    print(f"Total      : {total}")
    print(f"Correct    : {correct}")
    print(f"Skipped    : {skipped}")
    print(f"Accuracy   : {acc:.4f}")
    print("====================================")


if __name__ == "__main__":
    main()