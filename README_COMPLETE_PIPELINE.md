# IFSR完整流程说明

从CLT训练到IFSR训练的端到端指南

## 🔄 完整流程图

```
┌─────────────────────────────────────────────────────────────────┐
│ 第0步: CLT训练 (独立项目)                                       │
│ 位置: /data/xhl/clt-training                                    │
│ 输出: clt-gemma-2-2b-426k/ (sparsify格式)                      │
└─────────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────────┐
│ 第1步: CLT格式转换 (本项目)                                     │
│ 工具: src/clt/convert_clt.py                                    │
│ 输出: converted_clt_gemma2/ (circuit-tracer格式)               │
└─────────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────────┐
│ 第2步: 归因分析                                                 │
│ 脚本: src/attribution/batch_attribution.py                     │
│ 输入: Base/SFT模型 + 转换后的CLT + 验证数据                    │
│ 输出: attribution_graphs.pt (特征激活和边)                     │
└─────────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────────┐
│ 第3步: 错误边识别                                               │
│ 脚本: src/attribution/analyze_error_edges.py                   │
│ 输入: attribution_graphs.pt                                    │
│ 输出: error_edges.pt (错误边列表和权重)                        │
└─────────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────────┐
│ 第4步: IFSR训练                                                 │
│ 脚本: src/training/train_ifsr.py                               │
│ 输入: Base模型 + 转换后的CLT + error_edges.pt + 训练数据       │
│ 输出: IFSR训练的模型                                            │
└─────────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────────┐
│ 第5步: 评测                                                     │
│ 脚本: src/evaluation/eval_mnli.py                              │
│ 输入: IFSR模型 + 测试数据                                       │
│ 输出: 准确率等指标                                              │
└─────────────────────────────────────────────────────────────────┘
```

## 📂 关键文件和依赖关系

### CLT训练 (第0步)

**代码位置**: `/data/xhl/clt-training` (不在本项目中)

**训练命令**:
```bash
cd /data/xhl/clt-training
python -m sparsify \
    --model google/gemma-2-2b \
    --dataset ./hf_mnli_full_clt \
    --layers 18..25 \
    --num-latents 16384 \
    --n-targets 26 \
    --output-dir /data/workspace/models/clt-gemma-2-2b-426k
```

**输出格式** (sparsify格式):
```
clt-gemma-2-2b-426k/
├── W_enc_0.safetensors     # 编码器 层0
├── W_dec_0.safetensors     # 解码器 层0
├── W_enc_1.safetensors
├── W_dec_1.safetensors
├── ...
└── config.json
```

### 格式转换 (第1步)

**脚本**: `src/clt/convert_clt.py`

**为什么需要**:
- sparsify训练格式与circuit-tracer要求格式不同
- 需要转换目录结构和文件命名

**转换命令**:
```bash
python src/clt/convert_clt.py \
    --src /data/workspace/models/clt-gemma-2-2b-426k \
    --dst /data/workspace/converted_clt_gemma2 \
    --model-name gemma-2-2b \
    --hidden-size 2304 \
    --k 16
```

**输出格式** (circuit-tracer格式):
```
converted_clt_gemma2/
├── model.layers.0/
│   └── sae.safetensors    # 包含 W_enc, W_dec, b_enc, b_dec
├── model.layers.1/
│   └── sae.safetensors
├── ...
└── config.json
```

### 归因分析 (第2步)

**脚本**: `src/attribution/batch_mnli_attribution.py`

**输入**:
- 模型: Base或SFT的Gemma模型
- CLT: 转换后的CLT (circuit-tracer格式)
- 数据: MNLI验证集 (~200样本)

**CLT加载方式**:
```python
from circuit_tracer.transcoder.cross_layer_transcoder import load_clt

clt = load_clt(
    clt_path="/data/workspace/converted_clt_gemma2",
    feature_input_hook="hook_resid_mid",
    feature_output_hook="hook_mlp_out",
    device=device,
    dtype=torch.bfloat16,
)
```

**模型加载方式** (关键点):
```python
# 1. 先加载HF模型 (支持本地SFT模型)
hf_model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,  # 可以是本地路径
    torch_dtype=torch.bfloat16,
)
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

# 2. 包装为ReplacementModel (集成CLT)
from circuit_tracer.model import ReplacementModel

model = ReplacementModel.from_pretrained_and_transcoders(
    model_name="google/gemma-2-2b",  # HF官方名称
    hf_model=hf_model,               # 传入预加载的模型
    tokenizer=tokenizer,
    transcoder=clt,
    device=device,
)
```

**为什么这样加载**:
- TransformerLens默认会尝试从HF Hub下载
- 传入预加载的模型可以使用本地SFT模型
- 完全离线工作

**输出**:
```
attribution_results/
├── attribution_graphs.pt    # 所有样本的归因图
├── results.json             # 准确率等统计
└── stats.json               # 特征激活统计
```

### 错误边识别 (第3步)

**脚本**: `src/attribution/analyze_error_edges.py`

**算法**:
```python
for each edge (feature_i, feature_j):
    error_freq = count_in_incorrect / total_incorrect
    correct_freq = count_in_correct / total_correct
    
    if error_freq > 0.2 and correct_freq < 0.15:
        mark_as_error_edge()
        weight = error_freq / (correct_freq + ε)
```

**输出**:
```python
error_edges.pt = {
    "error_edges": [[src_idx, dst_idx], ...],  # [N, 2]
    "edge_weights": [weight1, weight2, ...],    # [N]
}
```

### IFSR训练 (第4步)

**脚本**: `src/training/train_ifsr.py`

**模型加载** (普通PyTorch方式):
```python
from transformers import AutoModelForCausalLM

model = AutoModelForCausalLM.from_pretrained(
    model_path,  # Base或SFT模型
    torch_dtype=torch.bfloat16,
    device_map={"": device},
)
```

**CLT加载** (与归因相同):
```python
from circuit_tracer.transcoder.cross_layer_transcoder import load_clt

clt = load_clt(
    clt_path=config.clt_path,
    feature_input_hook="hook_resid_mid",
    feature_output_hook="hook_mlp_out",
    device=device,
    dtype=torch.bfloat16,
    lazy_decoder=True,      # 训练时不需要decoder
    lazy_encoder=False,     # 需要encoder提取特征
)

# 冻结CLT
for param in clt.parameters():
    param.requires_grad = False
```

**训练循环**:
```python
for batch in dataloader:
    # 1. 正常前向传播
    outputs = model(**batch)
    ce_loss = outputs.loss
    
    # 2. 计算Edge Penalty
    penalty = edge_penalty_loss(model, batch["input_ids"], batch["attention_mask"])
    
    # 3. 总损失
    total_loss = ce_loss + config.penalty_weight * penalty
    
    # 4. 反向传播（只更新model，不更新CLT）
    total_loss.backward()
    optimizer.step()
```

### 评测 (第5步)

**脚本**: `src/evaluation/eval_mnli.py`

**关键点**: 不需要CLT！

```python
# 直接加载训练好的模型
model = AutoModelForCausalLM.from_pretrained(
    model_path,  # IFSR训练后的模型
)

# 正常推理
outputs = model.generate(...)
```

## 🔑 关键问题解答

### Q1: CLT训练代码在哪里？

**答**: 不在IFSR项目中，在独立的 `/data/xhl/clt-training` 项目。

原因:
- CLT训练是基于sparsify框架的大型系统
- 有独立的依赖和配置
- 作为预训练步骤，建议单独维护

### Q2: 格式不兼容如何解决？

**答**: 通过 `convert_clt.py` 转换脚本。

转换内容:
1. 目录结构: `W_enc_i.safetensors` → `model.layers.i/sae.safetensors`
2. 张量命名: 移除层索引后缀
3. 文件合并: 编码器和解码器合并到一个文件
4. 张量转置: 某些维度需要转置

### Q3: 模型是如何加载的？

**答**: 根据使用场景不同：

**归因分析** (需要circuit-tracer集成):
```python
# 1. 预加载HF模型
hf_model = AutoModelForCausalLM.from_pretrained(...)

# 2. 包装为ReplacementModel
model = ReplacementModel.from_pretrained_and_transcoders(
    model_name="google/gemma-2-2b",
    hf_model=hf_model,  # 传入预加载的模型
    transcoder=clt,
    ...
)
```

**IFSR训练** (普通PyTorch):
```python
# 直接加载，不需要ReplacementModel
model = AutoModelForCausalLM.from_pretrained(...)
```

**评测** (普通PyTorch):
```python
# 直接加载，不需要CLT
model = AutoModelForCausalLM.from_pretrained(...)
```

## 📝 添加到项目中

已创建详细文档: `docs/CLT_GUIDE.md`

包含:
- CLT训练流程
- 格式不兼容的详细说明
- 格式转换方案
- 在IFSR各阶段的使用方法
- 常见问题解答

## 🎯 总结

```
组件依赖关系:

CLT训练 (外部) → 格式转换 (本项目)
                      ↓
                归因分析 (需要转换后的CLT)
                      ↓
                错误边识别
                      ↓
                IFSR训练 (需要转换后的CLT)
                      ↓
                评测 (不需要CLT)
```

**关键点**:
1. ✅ CLT训练在独立项目
2. ✅ 格式转换是一次性操作
3. ✅ 归因和训练都需要转换后的CLT
4. ✅ 推理评测不需要CLT
5. ✅ CLT在IFSR训练中始终冻结
