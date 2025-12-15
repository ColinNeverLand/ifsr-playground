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
import gc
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
    parser.add_argument(
        "--model_path",
        type=str,
        default=None,
        help="可选：直接指定要归因的 LLM 权重目录；提供后将覆盖 --model_type 的默认路径",
    )
    parser.add_argument(
        "--tokenizer_path",
        type=str,
        default=None,
        help="可选：tokenizer 路径（默认与 --model_path 相同；若未提供 --model_path，则与内部默认模型路径相同）",
    )
    parser.add_argument(
        "--model_tag",
        type=str,
        default=None,
        help="可选：输出目录里使用的模型标签（默认 base/sft/custom）",
    )
    parser.add_argument('--dataset', type=str, default='validation_matched',
                        choices=['validation_matched', 'validation_mismatched'],
                        help='使用哪个验证集')
    parser.add_argument('--data_path', type=str, default=None,
                        help='可选，直接指定数据文件路径（JSONL）；若提供则忽略 --dataset')
    parser.add_argument('--data_format', type=str, default='mnli',
                        choices=['mnli', 'llamafactory'],
                        help='数据格式：mnli=原始 MNLI (premise/hypothesis/label)，llamafactory=instruction/input/output')
    parser.add_argument('--max_samples', type=int, default=None,
                        help='最多处理多少个样本（None=全部）')
    # 这里改成可调：默认 500；若启用 --low_memory 且用户未显式设置，则降到 profile 的默认值
    parser.add_argument('--max_feature_nodes', type=int, default=None,
                        help='归因图中最多包含多少个特征节点')
    parser.add_argument('--max_n_logits', type=int, default=None,
                        help='归因中考虑的 top logits 数量')
    parser.add_argument('--output_dir', type=str, default='/data/xhl/circuit-tracer/mnli_attribution_results',
                        help='结果保存目录')
    parser.add_argument('--clt_path', type=str, default='/data/workspace/models/clt-gemma-2-2b-426k',
                        help='CLT 权重目录（W_enc_*.safetensors / W_dec_*.safetensors）')
    parser.add_argument('--device', type=str, default='cuda',
                        help='运行设备')
    parser.add_argument('--low_memory', action='store_true',
                        help='使用低内存模式（若未显式设置 max_feature_nodes/max_n_logits，则使用 profile 默认值）')
    parser.add_argument(
        "--low_memory_profile",
        type=str,
        default="small",
        choices=["tiny", "small", "medium"],
        help="低内存档位：tiny(25/2)、small(50/3)、medium(100/5)",
    )
    
    args = parser.parse_args()
    
    # 默认值
    if args.max_feature_nodes is None:
        args.max_feature_nodes = 500
    if args.max_n_logits is None:
        args.max_n_logits = 5

    # 低内存模式：仅在用户未显式设置时覆盖（这里通过 None/default 的方式实现）
    if args.low_memory:
        profile = {
            "tiny": (25, 2),
            "small": (50, 3),
            "medium": (100, 5),
        }[args.low_memory_profile]
        # 注意：如果用户显式传了 max_feature_nodes/max_n_logits，我们尊重用户值
        # （当前已经把 None 转成默认值，因此用“是否显式传参”无法百分百判断；
        # 这里采用一种约定：用户想覆盖 low_memory，就直接传具体数值并关闭 low_memory）
        args.max_feature_nodes, args.max_n_logits = profile
        print("\n⚠️  低内存模式已启用")
        print(f"  - profile: {args.low_memory_profile}")
        print(f"  - max_feature_nodes: {args.max_feature_nodes}")
        print(f"  - max_n_logits: {args.max_n_logits}")
    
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
    if args.model_path is not None:
        MODEL_PATH = args.model_path
        MODEL_NAME = args.model_tag or "custom"
        print(f"✓ 使用自定义模型: {MODEL_PATH}")
    else:
        if args.model_type == 'base':
            MODEL_PATH = "/data/workspace/models/gemma-2-2b"  # 本地 base model
            MODEL_NAME = args.model_tag or "base"
            print(f"✓ 使用本地 base model: {MODEL_PATH}")
        else:
            MODEL_PATH = "/data/xhl/llamafactory_workspace/gemma2_mnli_fullsft_output"
            MODEL_NAME = args.model_tag or "sft"
    
    TOKENIZER_PATH = args.tokenizer_path or MODEL_PATH

    CLT_PATH = args.clt_path
    if args.data_path is not None:
        DATASET_PATH = args.data_path
    else:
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
    
    # 统一加载：只要给定 MODEL_PATH（base/sft/custom 都一致）
    hf_model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        torch_dtype=dtype,
    )
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_PATH)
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
        # 统一得到 gold_label_str 和 prompt
        if args.data_format == "mnli":
            premise = item["premise"]
            hypothesis = item["hypothesis"]
            gold_label = item["label"]  # 0=entailment, 1=neutral, 2=contradiction
            label_map = {0: "entailment", 1: "neutral", 2: "contradiction"}
            gold_label_str = label_map[gold_label]
            prompt = format_mnli_prompt(premise, hypothesis)
        else:
            # llamafactory 指令微调格式：instruction / input / output
            instruction = item["instruction"]
            inp = item["input"]
            gold_label_str = item["output"].strip().lower()
            # prompt 与训练时一致：指令 + 输入 + Answer:
            prompt = f"{instruction}\n{inp}\nAnswer:"
        
        # 获取模型预测（通过生成）
        try:
            # 生成预测文本
            predicted_text = get_model_prediction(model, tokenizer, prompt, device, max_new_tokens=8)
            predicted_label = extract_prediction(predicted_text)
            
            # 判断是否正确
            is_correct = (predicted_label == gold_label_str)
            
            # 运行归因
            # 低内存模式使用更小的batch_size
            attr_batch_size = 64 if args.low_memory else 256
            graph = attribute(
                prompt=prompt,
                model=model,
                max_n_logits=args.max_n_logits,
                desired_logit_prob=0.9,
                batch_size=attr_batch_size,  # 降低batch_size减少显存
                max_feature_nodes=args.max_feature_nodes,
                offload=None,
                verbose=False,  # 关闭详细输出
            )
            
            # 收集结果（立即移到CPU释放GPU内存）
            result = {
                'idx': idx,
                'premise': item.get('premise', ''),
                'hypothesis': item.get('hypothesis', ''),
                'gold_label': gold_label_str,
                'predicted_label': predicted_label,
                'is_correct': is_correct,
                'active_features': graph.active_features.cpu(),
                # selected_features 记录哪些 active_features 被提升为图中的“特征节点”
                # 这可以让后续分析根据层号过滤边
                'selected_features': graph.selected_features.cpu() if hasattr(graph, "selected_features") else None,
                'adjacency_matrix': graph.adjacency_matrix.cpu(),
                'logit_tokens': graph.logit_tokens.cpu(),
            }
            
            # 立即删除GPU上的graph对象
            del graph
            
            results.append(result)
            
            # 分类保存
            if is_correct:
                correct_graphs.append(result)
            else:
                incorrect_graphs.append(result)
            
        except Exception as e:
            error_str = str(e)
            # 简化OOM错误显示
            if "out of memory" in error_str.lower() or "oom" in error_str.lower():
                print(f"\n✗ 样本 {idx} 处理失败: OOM (显存不足)")
            elif len(error_str) > 100:
                print(f"\n✗ 样本 {idx} 处理失败: {error_str[:100]}...")
            else:
                print(f"\n✗ 样本 {idx} 处理失败: {error_str}")
        finally:
            # 🔑 关键修复: 清理GPU缓存，避免内存累积
            torch.cuda.empty_cache()
            gc.collect()
    
    print(f"\n✓ 归因完成")
    print(f"  - 总样本数: {len(results)}")
    print(f"  - 正确样本: {len(correct_graphs)}")
    print(f"  - 错误样本: {len(incorrect_graphs)}")
    if len(results) > 0:
        print(f"  - 准确率: {len(correct_graphs)/len(results)*100:.2f}%")
    else:
        print(f"  - 准确率: N/A (所有样本都失败)")
        print("\n⚠️  建议：")
        print("  1. 使用 --low_memory 选项降低内存需求")
        print("  2. 减少 --max_samples 数量")
        print("  3. 检查 nvidia-smi 确认GPU状态")
    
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
