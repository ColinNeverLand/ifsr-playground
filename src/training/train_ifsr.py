#!/usr/bin/env python
"""
用 CLT 归因矫正模型训练
在微调 gemma2-2b 时，添加错误边惩罚，防止模型形成错误激活路径

核心思想:
1. 标准 CE loss 用于学习任务
2. Edge penalty 用于抑制已知的错误激活路径
3. Loss = ce_loss + lambda * edge_penalty

使用方法:
    python train_with_edge_penalty.py \\
        --model_path /data/workspace/models/gemma-2-2b \\
        --clt_path /data/workspace/models/clt-gemma-2-2b-426k \\
        --error_edges_path mnli_attribution_results_200/.../error_edges.pt \\
        --output_dir ./output \\
        --penalty_weight 0.1
"""

#!/usr/bin/env python
import torch
import torch.nn as nn
import argparse
import json
from pathlib import Path
from tqdm import tqdm
from dataclasses import dataclass
from typing import Dict, List, Tuple

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)
from datasets import load_dataset
from torch.utils.data import DataLoader, Dataset

from circuit_tracer.transcoder.cross_layer_transcoder import load_clt


@dataclass
class TrainingConfig:
    """训练配置"""
    model_path: str
    clt_path: str
    error_edges_path: str
    output_dir: str
    
    # 数据
    train_data: str = "/data/xhl/Interpretable Feature-Space Regularization/mnli_dataset/train.jsonl"
    val_data: str = "/data/xhl/Interpretable Feature-Space Regularization/mnli_dataset/validation_matched.jsonl"
    max_length: int = 512
    
    # 训练超参数
    batch_size: int = 4
    gradient_accumulation_steps: int = 4
    num_epochs: int = 3
    learning_rate: float = 2e-5
    warmup_ratio: float = 0.1
    max_grad_norm: float = 1.0
    # 训练步数（按 optimizer step 计数；=0 表示不限制）
    max_steps: int = 0
    
    # 错误边惩罚
    penalty_weight: float = 0.1  # lambda
    penalty_type: str = "weighted"  # "binary" or "weighted"
    
    # 系统
    device: str = "cuda"
    dtype: str = "bfloat16"
    seed: int = 42


class EdgePenaltyLoss(nn.Module):
    """
    错误边惩罚 Loss
    
    计算公式:
    1. 通过 CLT encoder 得到特征激活: features = clt.encode(activations)
    2. 对每条错误边 (src, dst), 计算激活强度: 
       edge_activation = features[src] * features[dst]
    3. Penalty = sum(edge_activation * edge_weight)
    """
    
    def __init__(self, clt, error_edges: Dict, penalty_type: str = "weighted"):
        super().__init__()
        self.clt = clt
        self.penalty_type = penalty_type
        
        # 解析错误边
        edge_list = error_edges['error_edges']  # [N, 2]
        edge_weights = error_edges['edge_weights']  # [N]
        
        self.register_buffer('edge_src', edge_list[:, 0])  # [N]
        self.register_buffer('edge_dst', edge_list[:, 1])  # [N]
        self.register_buffer('edge_weights', edge_weights)  # [N]
        
        print(f"EdgePenaltyLoss initialized with {len(edge_list)} error edges")
    
    def compute_feature_activations(self, model, input_ids, attention_mask):
        """
        计算所有层的特征激活
        
        根据 CLT 的 feature_input_hook 和 feature_output_hook，我们需要：
        - feature_input_hook = "hook_resid_mid" (Attention 后，MLP 前的残差流)
        - feature_output_hook = "hook_mlp_out" (MLP 输出)
        
        对于 Gemma2，这对应 post_attention_layernorm 的输出
        
        Returns:
            features: [batch, n_layers, d_transcoder]
        """
        # 使用 hook 收集中间激活
        activations = {}
        
        def hook_fn(name):
            def fn(module, input, output):
                # output: [batch, seq_len, hidden_size]
                # 我们取最后一个 token 的激活（用于分类）
                activations[name] = output[:, -1, :].detach()  # [batch, hidden_size]
            return fn
        
        # 注册 hook - 在 post_attention_layernorm 之后（即 MLP 输入）
        hooks = []
        for i in range(model.config.num_hidden_layers):
            layer = model.model.layers[i]
            # post_attention_layernorm 的输出 = hook_resid_mid
            hook = layer.post_attention_layernorm.register_forward_hook(hook_fn(f"layer_{i}"))
            hooks.append(hook)
        
        # 前向传播
        with torch.no_grad():
            _ = model(input_ids=input_ids, attention_mask=attention_mask)
        
        # 移除 hooks
        for hook in hooks:
            hook.remove()
        
        # 通过 CLT encoder 编码
        # 将所有层的激活堆叠成 [n_layers, batch, d_model]
        activations_stacked = torch.stack(
            [activations[f"layer_{i}"] for i in range(model.config.num_hidden_layers)],
            dim=0
        )  # [n_layers, batch, d_model]
        
        # CLT.encode() 期望输入形状为 [n_layers, n_pos, d_model]
        # 但我们只有最后一个 token，所以 n_pos=1
        activations_stacked = activations_stacked.unsqueeze(2)  # [n_layers, batch, 1, d_model]
        
        # 调整形状以匹配 CLT.encode
        # encode 输入: [n_layers, batch, d_model]
        # encode 输出: [n_layers, batch, d_transcoder]
        features = self.clt.encode(activations_stacked.squeeze(2))  # [n_layers, batch, d_transcoder]
        
        # 调整为 [batch, n_layers, d_transcoder]
        features = features.transpose(0, 1)
        
        return features
    
    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        计算错误边惩罚
        
        Args:
            features: [batch, n_layers, d_transcoder] 特征激活
        
        Returns:
            penalty: scalar
        """
        batch_size = features.shape[0]
        
        # 展平成 [batch, n_features]
        # n_features = n_layers * d_transcoder
        features_flat = features.reshape(batch_size, -1)  # [batch, n_layers * d_transcoder]
        
        # 计算每条错误边的激活强度
        # edge_activation[i] = features[src[i]] * features[dst[i]]
        src_features = features_flat[:, self.edge_src]  # [batch, n_edges]
        dst_features = features_flat[:, self.edge_dst]  # [batch, n_edges]
        
        edge_activations = src_features * dst_features  # [batch, n_edges]
        
        if self.penalty_type == "weighted":
            # 加权惩罚：越显著的错误边，惩罚越大
            penalty = (edge_activations * self.edge_weights[None, :]).sum(dim=1).mean()
        else:
            # 二值惩罚：只要激活就惩罚
            penalty = edge_activations.sum(dim=1).mean()
        
        return penalty


def format_mnli_prompt(premise: str, hypothesis: str) -> str:
    """格式化 MNLI prompt"""
    return (
        "Determine the relationship between the following two sentences as one of: "
        "entailment, neutral, or contradiction.\n"
        f"Premise: {premise}\n"
        f"Hypothesis: {hypothesis}\n"
        "Answer:"
    )


def load_mnli_data(jsonl_path: str):
    """加载 MNLI 数据"""
    data = load_dataset("json", data_files={"data": jsonl_path})["data"]
    return data


def create_mnli_dataloader(
    data,
    tokenizer,
    batch_size: int,
    max_length: int = 512,
    shuffle: bool = True,
):
    """
    创建 MNLI DataLoader
    
    格式化为: prompt + answer
    只对 answer 部分计算 loss
    """
    from torch.utils.data import DataLoader, Dataset
    
    class MNLIDataset(Dataset):
        def __init__(self, data, tokenizer, max_length):
            self.data = data
            self.tokenizer = tokenizer
            self.max_length = max_length
            
            # 标签映射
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
            
            # 构造 prompt 和 answer
            prompt = format_mnli_prompt(premise, hypothesis)
            full_text = prompt + " " + label
            
            # Tokenize
            tokens = self.tokenizer(
                full_text,
                max_length=self.max_length,
                truncation=True,
                padding=False,  # 在 collate_fn 中做 padding
                return_tensors=None,
            )
            
            # 计算 prompt 长度（用于 mask labels）
            prompt_tokens = self.tokenizer(
                prompt,
                max_length=self.max_length,
                truncation=True,
                return_tensors=None,
            )
            prompt_length = len(prompt_tokens['input_ids'])
            
            return {
                'input_ids': tokens['input_ids'],
                'prompt_length': prompt_length,
            }
    
    def collate_fn(batch):
        """
        将 batch 中的样本 pad 到相同长度
        并构造 labels（只对 answer 部分计算 loss）
        """
        # 找到最大长度
        max_len = max(len(item['input_ids']) for item in batch)
        
        input_ids = []
        attention_mask = []
        labels = []
        
        for item in batch:
            ids = item['input_ids']
            prompt_len = item['prompt_length']
            
            # Left padding (Gemma2 要求)
            pad_len = max_len - len(ids)
            padded_ids = [tokenizer.pad_token_id] * pad_len + ids
            mask = [0] * pad_len + [1] * len(ids)
            
            # 构造 labels: prompt 部分用 -100 mask，answer 部分保留
            label = [-100] * (pad_len + prompt_len) + ids[prompt_len:]
            
            input_ids.append(padded_ids)
            attention_mask.append(mask)
            labels.append(label)
        
        return {
            'input_ids': torch.tensor(input_ids, dtype=torch.long),
            'attention_mask': torch.tensor(attention_mask, dtype=torch.long),
            'labels': torch.tensor(labels, dtype=torch.long),
        }
    
    dataset = MNLIDataset(data, tokenizer, max_length)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate_fn,
        num_workers=0,  # 避免多进程问题
    )
    
    return dataloader


def evaluate(model, dataloader, config: TrainingConfig):
    """在验证集上评估"""
    model.eval()
    
    total_loss = 0
    total_correct = 0
    total_samples = 0
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            input_ids = batch["input_ids"].to(config.device)
            attention_mask = batch["attention_mask"].to(config.device)
            labels = batch["labels"].to(config.device)
            
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )
            
            loss = outputs.loss
            total_loss += loss.item()
            
            # 计算准确率（简化版：检查最后一个 token 的预测）
            # 这里的准确率计算可能不够精确，仅供参考
            logits = outputs.logits[:, -1, :]  # [batch, vocab_size]
            predictions = logits.argmax(dim=-1)
            
            # 获取真实标签（label 中最后一个非 -100 的位置）
            for i in range(labels.shape[0]):
                label_tokens = labels[i][labels[i] != -100]
                if len(label_tokens) > 0:
                    true_token = label_tokens[-1]
                    pred_token = predictions[i]
                    if true_token == pred_token:
                        total_correct += 1
                    total_samples += 1
    
    accuracy = total_correct / total_samples if total_samples > 0 else 0
    avg_loss = total_loss / len(dataloader)
    
    return {
        'loss': avg_loss,
        'accuracy': accuracy,
    }


def train_epoch(
    model,
    clt,
    edge_penalty_loss,
    dataloader,
    optimizer,
    scheduler,
    config: TrainingConfig,
    epoch: int,
    optimizer_step: int = 0,
):
    """训练一个 epoch"""
    model.train()
    
    total_loss = 0
    total_ce_loss = 0
    total_penalty = 0
    n_batches = 0
    
    progress_bar = tqdm(dataloader, desc=f"Epoch {epoch+1}")
    
    for step, batch in enumerate(progress_bar):
        # 数据移到设备
        input_ids = batch["input_ids"].to(config.device)
        attention_mask = batch["attention_mask"].to(config.device)
        labels = batch["labels"].to(config.device)
        
        # 前向传播（标准 CE loss）
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
        )
        ce_loss = outputs.loss
        
        # 计算特征激活（用于 edge penalty）
        with torch.no_grad():
            features = edge_penalty_loss.compute_feature_activations(
                model, input_ids, attention_mask
            )
        
        # 计算错误边惩罚
        penalty = edge_penalty_loss(features)
        
        # 总 loss
        loss = ce_loss + config.penalty_weight * penalty
        
        # 反向传播
        loss = loss / config.gradient_accumulation_steps
        loss.backward()
        
        # 梯度累积
        if (step + 1) % config.gradient_accumulation_steps == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            optimizer_step += 1
            # 按 optimizer step 计的最大步数控制（用于快速实验/2000 steps）
            if config.max_steps and optimizer_step >= config.max_steps:
                # 先把当前 batch 的统计计入，再退出
                pass
        
        # 统计
        total_loss += loss.item() * config.gradient_accumulation_steps
        total_ce_loss += ce_loss.item()
        total_penalty += penalty.item()
        n_batches += 1
        
        # 更新进度条
        if step % 10 == 0:
            progress_bar.set_postfix({
                "loss": f"{total_loss/(step+1):.4f}",
                "ce": f"{total_ce_loss/(step+1):.4f}",
                "penalty": f"{total_penalty/(step+1):.4f}",
            })

        # 如果刚刚完成了一个 optimizer step，且达到 max_steps，提前结束 epoch
        if config.max_steps and optimizer_step >= config.max_steps:
            break
    
    return {
        "loss": total_loss / max(1, n_batches),
        "ce_loss": total_ce_loss / max(1, n_batches),
        "penalty": total_penalty / max(1, n_batches),
        "optimizer_step": optimizer_step,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--clt_path", type=str, required=True)
    parser.add_argument("--error_edges_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--train_data", type=str, default="/data/xhl/Interpretable Feature-Space Regularization/mnli_dataset/train.jsonl")
    parser.add_argument("--val_data", type=str, default="/data/xhl/Interpretable Feature-Space Regularization/mnli_dataset/validation_matched.jsonl")
    parser.add_argument("--penalty_weight", type=float, default=0.1)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_epochs", type=int, default=3)
    parser.add_argument("--learning_rate", type=float, default=2e-5)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4)
    parser.add_argument(
        "--max_steps",
        type=int,
        default=0,
        help="最大训练步数（按 optimizer step 计数；0=不限制，按 num_epochs 跑完）",
    )
    
    args = parser.parse_args()
    
    # 创建配置
    config = TrainingConfig(
        model_path=args.model_path,
        clt_path=args.clt_path,
        error_edges_path=args.error_edges_path,
        output_dir=args.output_dir,
        train_data=args.train_data,
        val_data=args.val_data,
        penalty_weight=args.penalty_weight,
        batch_size=args.batch_size,
        num_epochs=args.num_epochs,
        learning_rate=args.learning_rate,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        max_steps=args.max_steps,
    )
    
    print("="*80)
    print("用 CLT 归因矫正模型训练")
    print("="*80)
    print(f"Model: {config.model_path}")
    print(f"CLT: {config.clt_path}")
    print(f"Error edges: {config.error_edges_path}")
    print(f"Penalty weight: {config.penalty_weight}")
    print("="*80)
    
    # 加载模型
    print("\n[1/5] 加载模型...")
    device = torch.device(config.device)
    dtype = torch.bfloat16 if config.dtype == "bfloat16" else torch.float32
    
    model = AutoModelForCausalLM.from_pretrained(
        config.model_path,
        torch_dtype=dtype,
        device_map={"": device},
    )
    tokenizer = AutoTokenizer.from_pretrained(config.model_path)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    
    print(f"✓ 模型加载成功")
    
    # 加载 CLT（冻结，仅用于计算特征）
    print("\n[2/5] 加载 CLT...")
    clt = load_clt(
        clt_path=config.clt_path,
        feature_input_hook="hook_resid_mid",
        feature_output_hook="hook_mlp_out",
        device=device,
        dtype=dtype,
        lazy_decoder=True,
        lazy_encoder=False,  # 需要 encoder
    )
    # 冻结 CLT
    for param in clt.parameters():
        param.requires_grad = False
    
    print(f"✓ CLT 加载成功（已冻结）")
    
    # 加载错误边
    print("\n[3/5] 加载错误边...")
    error_edges = torch.load(config.error_edges_path, map_location=device)
    edge_penalty_loss = EdgePenaltyLoss(clt, error_edges, config.penalty_type)
    edge_penalty_loss = edge_penalty_loss.to(device)
    
    print(f"✓ 错误边加载成功")
    print(f"  - 错误边数量: {len(error_edges['error_edges'])}")
    
    # 加载数据
    print("\n[4/5] 加载数据...")
    train_data = load_mnli_data(config.train_data)
    print(f"✓ 训练数据: {len(train_data)} 样本")
    
    # 创建 DataLoader
    train_dataloader = create_mnli_dataloader(
        train_data,
        tokenizer,
        batch_size=config.batch_size,
        max_length=config.max_length,
        shuffle=True,
    )
    print(f"✓ DataLoader 创建成功: {len(train_dataloader)} batches")
    
    # 验证集（可选）
    if Path(config.val_data).exists():
        val_data = load_mnli_data(config.val_data)
        val_dataloader = create_mnli_dataloader(
            val_data,
            tokenizer,
            batch_size=config.batch_size,
            max_length=config.max_length,
            shuffle=False,
        )
        print(f"✓ 验证数据: {len(val_data)} 样本")
    else:
        val_dataloader = None
    
    # 优化器和调度器
    print("\n[5/6] 配置优化器...")
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    
    # scheduler 也按 optimizer step 计数
    total_steps = len(train_dataloader) * config.num_epochs // config.gradient_accumulation_steps
    if config.max_steps and config.max_steps < total_steps:
        total_steps = config.max_steps
    warmup_steps = int(total_steps * config.warmup_ratio)
    
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )
    print(f"✓ 优化器配置完成")
    print(f"  - Total steps: {total_steps}")
    print(f"  - Warmup steps: {warmup_steps}")
    
    # 训练循环
    print("\n[6/6] 开始训练...")
    print("=" * 80)
    
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    best_val_loss = float('inf')
    optimizer_step = 0
    
    for epoch in range(config.num_epochs):
        print(f"\nEpoch {epoch + 1}/{config.num_epochs}")
        print("-" * 80)
        
        # 训练
        train_metrics = train_epoch(
            model,
            clt,
            edge_penalty_loss,
            train_dataloader,
            optimizer,
            scheduler,
            config,
            epoch,
            optimizer_step=optimizer_step,
        )
        optimizer_step = train_metrics.get("optimizer_step", optimizer_step)
        
        print(f"\nTrain - Loss: {train_metrics['loss']:.4f}, "
              f"CE: {train_metrics['ce_loss']:.4f}, "
              f"Penalty: {train_metrics['penalty']:.4f}")
        
        # 验证（如果有）
        if val_dataloader is not None:
            val_metrics = evaluate(model, val_dataloader, config)
            print(f"Val   - Loss: {val_metrics['loss']:.4f}, "
                  f"Accuracy: {val_metrics['accuracy']:.4f}")
            
            # 保存最佳模型
            if val_metrics['loss'] < best_val_loss:
                best_val_loss = val_metrics['loss']
                save_path = output_dir / "best_model"
                model.save_pretrained(save_path)
                tokenizer.save_pretrained(save_path)
                print(f"✓ 保存最佳模型到: {save_path}")
        
        # 定期保存 checkpoint
        if (epoch + 1) % 1 == 0:
            checkpoint_path = output_dir / f"checkpoint-epoch-{epoch+1}"
            model.save_pretrained(checkpoint_path)
            tokenizer.save_pretrained(checkpoint_path)
            print(f"✓ 保存 checkpoint 到: {checkpoint_path}")

        # 达到 max_steps 则提前结束训练循环
        if config.max_steps and optimizer_step >= config.max_steps:
            print(f"✓ 已达到 max_steps={config.max_steps}（optimizer steps），提前结束训练")
            break
    
    print("\n=" * 80)
    print("✓ 训练完成！")
    print("=" * 80)
    print(f"\n模型保存在: {config.output_dir}")
    print("\n下一步:")
    print("  1. 评估训练后的模型:")
    print(f"     python eval_gemma2_mnli_gen.py --model_name_or_path {config.output_dir}/best_model")
    print("  2. 重新做归因，检查错误边是否减少:")
    print(f"     python batch_mnli_attribution.py --model_type sft --max_samples 200")


if __name__ == "__main__":
    main()
