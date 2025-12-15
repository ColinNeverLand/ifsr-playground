#!/usr/bin/env python
"""
批量对 MNLI 验证集运行归因分析
可以选择使用 base model 或 SFT model

Usage:
    python batch_mnli_attribution.py --model_type base --max_samples 100
    python batch_mnli_attribution.py --model_type sft --max_samples 100
"""

import torch
import json
import argparse
from pathlib import Path
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM

from circuit_tracer.transcoder.cross_layer_transcoder import load_clt
from circuit_tracer.replacement_model import ReplacementModel
from circuit_tracer.attribution.attribute import attribute


def load_mnli_data(jsonl_path, max_samples=None):
    """加载 MNLI 数据"""
    data = []
    with open(jsonl_path, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if max_samples and i >= max_samples:
                break
            data.append(json.loads(line))
    return data


def format_mnli_prompt(premise, hypothesis):
    """格式化 MNLI prompt（和 LLaMAFactory 训练时一致）"""
    prompt = (
        "Determine the relationship between the following two sentences as one of: "
        "entailment, neutral, or contradiction.\n"
        f"Premise: {premise}\n"
        f"Hypothesis: {hypothesis}\n"
        "Answer:"
    )
    return prompt


def extract_prediction(text):
    """从生成文本中提取预测标签（和 eval_gemma2_mnli_gen.py 一致）"""
    text_lower = text.lower().strip()
    
    # 优先匹配完整词
    if 'entailment' in text_lower:
        return 'entailment'
    elif 'contradiction' in text_lower:
        return 'contradiction'
    elif 'neutral' in text_lower:
        return 'neutral'
    
    # 匹配变体
    if 'entails' in text_lower or 'entailed' in text_lower:
        return 'entailment'
    elif 'contradict' in text_lower or 'inconsistent' in text_lower:
        return 'contradiction'
    elif 'not sure' in text_lower or 'could be true or false' in text_lower:
        return 'neutral'
    
    return None


def get_model_prediction(model, tokenizer, prompt, device, max_new_tokens=8):
    """
    使用模型生成预测
    注意: ReplacementModel 继承自 HookedTransformer，需要用特殊方式生成
    """
    # Tokenize
    tokens = tokenizer(prompt, return_tensors="pt", padding=True, truncation=True, max_length=512)
    input_ids = tokens['input_ids'].to(device)
    prompt_len = input_ids.shape[1]
    
    # 使用贪心解码生成
    with torch.no_grad():
        generated_ids = input_ids.clone()
        
        for _ in range(max_new_tokens):
            # 前向传播
            logits = model(generated_ids)  # [batch, seq_len, vocab_size]
            
            # 取最后一个 token 的 logits
            next_token_logits = logits[0, -1, :]
            
            # 贪心选择
            next_token = next_token_logits.argmax(dim=-1, keepdim=True)
            
            # 拼接
            generated_ids = torch.cat([generated_ids, next_token.unsqueeze(0)], dim=1)
            
            # 如果生成了 EOS，停止
            if next_token.item() == tokenizer.eos_token_id:
                break
        
        # 解码生成的部分
        gen_ids = generated_ids[0, prompt_len:]
        gen_text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        
    return gen_text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_type', type=str, default='base', choices=['base', 'sft'],
                        help='使用 base model 还是 SFT model')
    parser.add_argument('--dataset', type=str, default='validation_matched',
                        choices=['validation_matched', 'validation_mismatched'],
                        help='使用哪个验证集')
    parser.add_argument('--max_samples', type=int, default=None,
                        help='最多处理多少个样本（None=全部）')
    parser.add_argument('--max_feature_nodes', type=int, default=500,
                        help='归因图中最多包含多少个特征节点')
    parser.add_argument('--max_n_logits', type=int, default=5,
                        help='归因中考虑的 top logits 数量')
    parser.add_argument('--output_dir', type=str, default='/data/xhl/circuit-tracer/mnli_attribution_results',
                        help='结果保存目录')
    parser.add_argument('--device', type=str, default='cuda',
                        help='运行设备')
    
    args = parser.parse_args()
    
    print("="*80)
    print(f"批量 MNLI 归因分析")
    print("="*80)
    print(f"模型类型: {args.model_type}")
    print(f"数据集: {args.dataset}")
    print(f"最大样本数: {args.max_samples if args.max_samples else '全部'}")
    print(f"最大特征节点: {args.max_feature_nodes}")
    print(f"设备: {args.device}")
    print("="*80)
    
    # 配置路径
    if args.model_type == 'base':
        MODEL_PATH = "/data/workspace/models/gemma-2-2b"  # 本地 base model
        MODEL_NAME = "base"
        print(f"✓ 使用本地 base model: {MODEL_PATH}")
    else:
        MODEL_PATH = "/data/xhl/llamafactory_workspace/gemma2_mnli_fullsft_output"
        MODEL_NAME = "sft"
    
    CLT_PATH = "/data/workspace/models/clt-gemma-2-2b-426k"
    DATASET_PATH = f"/data/xhl/Interpretable Feature-Space Regularization/mnli_dataset/{args.dataset}.jsonl"
    
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    
    # 创建输出目录
    output_dir = Path(args.output_dir) / f"{MODEL_NAME}_{args.dataset}"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n✓ 输出目录: {output_dir}")
    
    # Step 1: 加载数据
    print(f"\n[1/5] 加载 MNLI 数据...")
    data = load_mnli_data(DATASET_PATH, max_samples=args.max_samples)
    print(f"✓ 加载了 {len(data)} 个样本")
    
    # Step 2: 加载 CLT
    print(f"\n[2/5] 加载 CLT...")
    clt = load_clt(
        clt_path=CLT_PATH,
        feature_input_hook="hook_resid_mid",
        feature_output_hook="hook_mlp_out",
        device=device,
        dtype=dtype,
        lazy_decoder=True,
        lazy_encoder=True,
    )
    print(f"✓ CLT 加载成功 (n_layers={clt.n_layers}, d_transcoder={clt.d_transcoder})")
    
    # Step 3: 加载模型
    print(f"\n[3/5] 加载模型...")
    
    if args.model_type == 'base':
        # 对于本地 base model，使用和 SFT 相同的加载方式
        hf_model = AutoModelForCausalLM.from_pretrained(
            MODEL_PATH,
            torch_dtype=dtype,
        )
        tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
        
        model = ReplacementModel.from_pretrained_and_transcoders(
            model_name="google/gemma-2-2b",  # 用官方名称获取配置
            transcoders=clt,
            hf_model=hf_model,
            tokenizer=tokenizer,
            device=device,
            dtype=dtype,
            default_prepend_bos=True,
            default_padding_side="left",
        )
    else:
        # SFT model: 先加载 HF 模型和 tokenizer
        hf_model = AutoModelForCausalLM.from_pretrained(
            MODEL_PATH,
            torch_dtype=dtype,
        )
        tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
        
        model = ReplacementModel.from_pretrained_and_transcoders(
            model_name="google/gemma-2-2b",
            transcoders=clt,
            hf_model=hf_model,
            tokenizer=tokenizer,
            device=device,
            dtype=dtype,
            default_prepend_bos=True,
            default_padding_side="left",
        )
    
    print(f"✓ 模型加载成功")
    print(f"  - model_name: {model.cfg.model_name}")
    print(f"  - n_layers: {model.cfg.n_layers}")
    print(f"  - device: {model.cfg.device}")
    
    # Step 4: 批量运行归因
    print(f"\n[4/5] 批量运行归因...")
    
    results = []
    correct_graphs = []
    incorrect_graphs = []
    
    for idx, item in enumerate(tqdm(data, desc="Processing")):
        premise = item['premise']
        hypothesis = item['hypothesis']
        gold_label = item['label']  # 0=entailment, 1=neutral, 2=contradiction
        
        # 映射标签
        label_map = {0: 'entailment', 1: 'neutral', 2: 'contradiction'}
        gold_label_str = label_map[gold_label]
        
        # 格式化 prompt
        prompt = format_mnli_prompt(premise, hypothesis)
        
        # 获取模型预测（通过生成）
        try:
            # 生成预测文本
            predicted_text = get_model_prediction(model, tokenizer, prompt, device, max_new_tokens=8)
            predicted_label = extract_prediction(predicted_text)
            
            # 判断是否正确
            is_correct = (predicted_label == gold_label_str)
            
            # 运行归因
            graph = attribute(
                prompt=prompt,
                model=model,
                max_n_logits=args.max_n_logits,
                desired_logit_prob=0.9,
                batch_size=256,
                max_feature_nodes=args.max_feature_nodes,
                offload=None,
                verbose=False,  # 关闭详细输出
            )
            
            # 收集结果
            result = {
                'idx': idx,
                'premise': premise,
                'hypothesis': hypothesis,
                'gold_label': gold_label_str,
                'predicted_label': predicted_label,
                'is_correct': is_correct,
                'active_features': graph.active_features.cpu(),
                'adjacency_matrix': graph.adjacency_matrix.cpu(),
                'logit_tokens': graph.logit_tokens.cpu(),
            }
            
            results.append(result)
            
            # 分类保存
            if is_correct:
                correct_graphs.append(result)
            else:
                incorrect_graphs.append(result)
            
        except Exception as e:
            print(f"\n✗ 样本 {idx} 处理失败: {e}")
            continue
    
    print(f"\n✓ 归因完成")
    print(f"  - 总样本数: {len(results)}")
    print(f"  - 正确样本: {len(correct_graphs)}")
    print(f"  - 错误样本: {len(incorrect_graphs)}")
    print(f"  - 准确率: {len(correct_graphs)/len(results)*100:.2f}%")
    
    # Step 5: 保存结果
    print(f"\n[5/5] 保存结果...")
    
    # 保存统计信息
    stats = {
        'model_type': args.model_type,
        'model_path': MODEL_PATH,
        'dataset': args.dataset,
        'total_samples': len(results),
        'correct_samples': len(correct_graphs),
        'incorrect_samples': len(incorrect_graphs),
        'accuracy': len(correct_graphs)/len(results) if results else 0,
    }
    
    with open(output_dir / 'stats.json', 'w') as f:
        json.dump(stats, f, indent=2)
    
    # 保存详细结果（不包括大矩阵）
    results_light = []
    for r in results:
        results_light.append({
            'idx': r['idx'],
            'premise': r['premise'],
            'hypothesis': r['hypothesis'],
            'gold_label': r['gold_label'],
            'predicted_label': r['predicted_label'],
            'is_correct': r['is_correct'],
            'n_active_features': r['active_features'].shape[0],
            'n_edges': (r['adjacency_matrix'] != 0).sum().item(),
        })
    
    with open(output_dir / 'results.json', 'w') as f:
        json.dump(results_light, f, indent=2)
    
    # 保存归因图（PyTorch 格式）
    torch.save({
        'correct_graphs': correct_graphs,
        'incorrect_graphs': incorrect_graphs,
    }, output_dir / 'attribution_graphs.pt')
    
    print(f"✓ 结果已保存到: {output_dir}")
    print(f"  - stats.json: 统计信息")
    print(f"  - results.json: 详细结果（不含矩阵）")
    print(f"  - attribution_graphs.pt: 完整归因图")
    
    print("\n" + "="*80)
    print("✓ 批量归因完成！")
    print("="*80)
    print("\n下一步: 运行错误边分析")
    print("  python analyze_error_edges.py --input_dir", output_dir)


if __name__ == "__main__":
    main()
