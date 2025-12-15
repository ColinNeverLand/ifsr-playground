#!/usr/bin/env python
"""
测试本地 Gemma2 MNLI-SFT 模型 + 本地 CLT 的集成
不需要访问 HuggingFace Hub
"""
import torch
from transformers import AutoTokenizer
from circuit_tracer.transcoder.cross_layer_transcoder import load_clt
from circuit_tracer.replacement_model import ReplacementModel
from circuit_tracer.attribution.attribute import attribute

def main():
    print("="*80)
    print("Step 1: 配置路径和设备")
    print("="*80)
    
    # 路径配置
    SFT_PATH = "/data/xhl/llamafactory_workspace/gemma2_mnli_fullsft_output"
    CLT_PATH = "/data/workspace/models/clt-gemma-2-2b-426k"
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    
    print(f"SFT Model Path: {SFT_PATH}")
    print(f"CLT Path: {CLT_PATH}")
    print(f"Device: {device}")
    print(f"Dtype: {dtype}")
    
    print("\n" + "="*80)
    print("Step 2: 加载本地 CLT (mntss 格式)")
    print("="*80)
    
    clt = load_clt(
        clt_path=CLT_PATH,
        feature_input_hook="hook_resid_mid",   # 和 circuit-tracer demo 一致
        feature_output_hook="hook_mlp_out",
        device=device,
        dtype=dtype,
        lazy_decoder=True,   # 节省显存
        lazy_encoder=True,   # 按需加载
    )
    
    print(f"✓ CLT 加载成功")
    print(f"  - n_layers: {clt.n_layers}")
    print(f"  - d_transcoder: {clt.d_transcoder}")
    print(f"  - d_model: {clt.d_model}")
    print(f"  - lazy_decoder: {clt.lazy_decoder}")
    print(f"  - lazy_encoder: {clt.lazy_encoder}")
    
    print("\n" + "="*80)
    print("Step 3: 用 TransformerLens 加载本地 SFT 模型 + CLT 构造 ReplacementModel")
    print("="*80)
    
    # 因为 TransformerLens 的 get_official_model_name 不支持本地路径，
    # 我们需要先手动加载 HF 模型和 tokenizer，然后传给 from_pretrained_and_transcoders
    print("  3.1 先从本地加载 HF 模型...")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    # 不使用 device_map="auto"，让 TransformerLens 控制设备分配
    hf_model = AutoModelForCausalLM.from_pretrained(
        SFT_PATH,
        torch_dtype=dtype,
        # 暂时不指定设备，让它在 CPU 上加载，后续会移到正确设备
    )
    print(f"  ✓ HF 模型加载成功")
    
    print("  3.2 从本地加载 tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(SFT_PATH)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    print(f"  ✓ Tokenizer 加载成功")
    
    # 获取 config 来推断模型类型
    print("  3.3 推断模型配置...")
    if "gemma-2" in hf_model.config._name_or_path.lower() or hf_model.config.architectures[0] == "Gemma2ForCausalLM":
        official_model_name = "google/gemma-2-2b"  # 使用官方名称但传入本地权重
    else:
        official_model_name = "google/gemma-2b"
    
    print(f"  ✓ 使用 model_name: {official_model_name} (但权重来自 {SFT_PATH})")
    
    # 现在用官方名称 + hf_model + tokenizer 构造 ReplacementModel
    print("  3.4 构造 ReplacementModel...")
    model = ReplacementModel.from_pretrained_and_transcoders(
        model_name=official_model_name,   # 官方名称，用于获取正确的 config
        transcoders=clt,
        hf_model=hf_model,  # 但实际权重来自我们加载的本地 SFT 模型
        tokenizer=tokenizer,  # 本地 tokenizer
        device=device,
        dtype=dtype,
        default_prepend_bos=True,
        default_padding_side="left",
    )
    
    print(f"✓ ReplacementModel 构建成功")
    print(f"  - model_name: {model.cfg.model_name}")
    print(f"  - n_layers: {model.cfg.n_layers}")
    print(f"  - d_model: {model.cfg.d_model}")
    print(f"  - d_vocab: {model.cfg.d_vocab}")
    print(f"  - device: {model.cfg.device}")
    
    print("\n" + "="*80)
    print("Step 4: 验证 tokenizer")
    print("="*80)
    
    print(f"✓ Tokenizer 已集成到 ReplacementModel")
    print(f"  - vocab_size: {len(model.tokenizer)}")
    print(f"  - pad_token_id: {model.tokenizer.pad_token_id}")
    print(f"  - bos_token_id: {model.tokenizer.bos_token_id}")
    
    print("\n" + "="*80)
    print("Step 5: 构造一个 MNLI 测试样本")
    print("="*80)
    
    prompt = (
        "Determine the relationship between the following two sentences as one of: "
        "entailment, neutral, or contradiction.\n"
        "Premise: The boy is playing soccer in the park.\n"
        "Hypothesis: A child is playing a sport outdoors.\n"
        "Answer:"
    )
    
    print("Prompt:")
    print(prompt)
    
    # 测试 tokenization
    tokens = tokenizer(prompt, return_tensors="pt")
    print(f"\n✓ Tokenization 成功")
    print(f"  - input_ids shape: {tokens['input_ids'].shape}")
    print(f"  - 第一个 token: {tokens['input_ids'][0, 0].item()}")
    
    print("\n" + "="*80)
    print("Step 6: 测试前向传播")
    print("="*80)
    
    with torch.no_grad():
        logits = model(tokens['input_ids'].to(device))
    
    print(f"✓ 前向传播成功")
    print(f"  - logits shape: {logits.shape}")
    print(f"  - logits[-1, :5]: {logits[0, -1, :5]}")
    
    # 看看 top-5 预测
    top5_logits, top5_tokens = torch.topk(logits[0, -1], 5)
    print(f"\n  Top-5 预测 tokens:")
    for i, (logit, token_id) in enumerate(zip(top5_logits, top5_tokens)):
        token_str = tokenizer.decode([token_id])
        print(f"    {i+1}. '{token_str}' (token_id={token_id.item()}, logit={logit.item():.3f})")
    
    print("\n" + "="*80)
    print("Step 7: 运行 attribution (小规模测试)")
    print("="*80)
    
    try:
        graph = attribute(
            prompt=prompt,
            model=model,
            max_n_logits=5,          # 看最重要的 5 个 logit
            desired_logit_prob=0.9,
            batch_size=256,
            max_feature_nodes=500,   # 先小规模测试
            offload=None,
            verbose=True,
        )
        
        print(f"\n✓ Attribution 计算成功!")
        print(f"  - active_features shape: {graph.active_features.shape}")
        print(f"  - adjacency_matrix shape: {graph.adjacency_matrix.shape}")
        print(f"  - logit_tokens: {graph.logit_tokens}")
        print(f"  - 对应的 tokens: {[tokenizer.decode([t]) for t in graph.logit_tokens]}")
        
        # 检查一些边的强度
        adj = graph.adjacency_matrix
        if adj.numel() > 0:
            print(f"\n  边权重统计:")
            print(f"    - 非零边数: {(adj != 0).sum().item()}")
            print(f"    - 最大边权重: {adj.abs().max().item():.6f}")
            print(f"    - 平均边权重: {adj.abs().mean().item():.6f}")
        
    except Exception as e:
        print(f"\n✗ Attribution 失败:")
        print(f"  Error: {e}")
        import traceback
        traceback.print_exc()
        return
    
    print("\n" + "="*80)
    print("✓ 所有测试通过！")
    print("="*80)
    print("\n下一步可以:")
    print("  1. 在 validation_matched.jsonl 上批量跑归因")
    print("  2. 统计错误样本和正确样本的激活边差异")
    print("  3. 设计罚项并集成到训练中")


if __name__ == "__main__":
    main()
