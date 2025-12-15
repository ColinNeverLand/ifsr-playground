# CLT训练、格式转换与加载指南

本文档详细说明CLT的训练、格式转换和在IFSR中的使用。

## 目录

1. [CLT训练](#clt训练)
2. [格式不兼容问题](#格式不兼容问题)
3. [格式转换方案](#格式转换方案)
4. [CLT加载流程](#clt加载流程)
5. [在IFSR中使用](#在ifsr中使用)

---

## CLT训练

### 训练代码位置

**CLT训练代码不在本项目中**，而是在独立的仓库：

```
/data/xhl/clt-training/  (基于sparsify框架)
```

这是一个基于 [Anthropic的sparsify](https://github.com/anthropics/sae-training) 框架的训练系统。

### 训练流程

```bash
# 1. 准备数据
# 构建MNLI训练数据集
python prepare_hf_dataset.py \
    --dataset mnli \
    --output_dir ./hf_mnli_full_clt

# 2. 训练CLT
python -m sparsify \
    --model google/gemma-2-2b \
    --dataset ./hf_mnli_full_clt \
    --layers 18..25 \                    # 最后8层
    --expansion-factor 64 \
    --num-latents 16384 \
    --n-targets 26 \                     # 跨层连接数
    --k 16 \                             # 稀疏性
    --optimizer adam8 \
    --output-dir /data/workspace/models/clt-gemma-2-2b-426k
```

### 训练输出格式

训练完成后，CLT以以下格式保存：

```
clt-gemma-2-2b-426k/
├── W_enc_0.safetensors     # Encoder权重 (层0)
├── W_dec_0.safetensors     # Decoder权重 (层0)
├── W_enc_1.safetensors     # Encoder权重 (层1)
├── W_dec_1.safetensors     # Decoder权重 (层1)
├── ...
└── config.json             # 配置信息
```

**每个文件内部结构**：

`W_enc_i.safetensors`:
```python
{
    "W_enc_i": Tensor[num_latents, d_in],    # 编码器权重
    "b_enc_i": Tensor[num_latents],          # 编码器偏置
    "b_dec_i": Tensor[d_in]                  # 解码器偏置
}
```

`W_dec_i.safetensors`:
```python
{
    "W_dec_i": Tensor[num_latents, n_targets, d_in]  # 多目标解码器
}
```

---

## 格式不兼容问题

### 问题描述

训练出的CLT格式与 `circuit-tracer` 要求的格式不兼容：

#### sparsify训练格式
```
clt-gemma-2-2b-426k/
├── W_enc_0.safetensors    # ❌ 文件名不对
├── W_dec_0.safetensors
└── config.json
```

#### circuit-tracer要求格式
```
clt-gemma-2-2b/
├── model.layers.0/         # ✅ 需要层级目录
│   └── sae.safetensors    # ✅ 固定文件名
├── model.layers.1/
│   └── sae.safetensors
└── config.json
```

### 具体不兼容点

1. **目录结构**：
   - sparsify: 平铺的 `W_enc_i.safetensors` 文件
   - circuit-tracer: 层级目录 `model.layers.i/sae.safetensors`

2. **文件名**：
   - sparsify: `W_enc_i.safetensors`, `W_dec_i.safetensors`
   - circuit-tracer: 统一的 `sae.safetensors`

3. **张量键名**：
   - sparsify: `W_enc_i`, `W_dec_i`, `b_enc_i`, `b_dec_i`
   - circuit-tracer: `W_enc`, `W_dec`, `b_enc`, `b_dec`

4. **多文件 vs 单文件**：
   - sparsify: 编码器和解码器分开保存
   - circuit-tracer: 所有权重在一个文件中

---

## 格式转换方案

### 转换脚本: `convert_clt.py`

我们实现了一个转换脚本来解决格式不兼容问题：

**位置**: `src/clt/convert_clt.py`

### 转换过程

```python
# 伪代码
for each layer i:
    # 1. 从sparsify格式加载
    W_enc, b_enc, b_dec = load_from(f"W_enc_{i}.safetensors")
    W_dec = load_from(f"W_dec_{i}.safetensors")
    
    # 2. 转换张量形状和命名
    W_enc_T = W_enc.T  # (num_latents, d_in) → (d_in, num_latents)
    
    # 3. 保存为circuit-tracer格式
    save_to(f"model.layers.{i}/sae.safetensors", {
        "W_enc": W_enc_T,
        "b_enc": b_enc,
        "b_dec": b_dec,
        "W_dec": W_dec  # (num_latents, n_targets, d_in)
    })
```

### 使用方法

```bash
# 转换CLT格式
python src/clt/convert_clt.py \
    --src /data/workspace/models/clt-gemma-2-2b-426k \
    --dst /data/workspace/converted_clt_gemma2 \
    --model-name gemma-2-2b \
    --hidden-size 2304 \
    --k 16
```

### 转换后的目录结构

```
converted_clt_gemma2/
├── model.layers.0/
│   └── sae.safetensors   # 包含 W_enc, W_dec, b_enc, b_dec
├── model.layers.1/
│   └── sae.safetensors
├── ...
├── model.layers.7/
│   └── sae.safetensors
└── config.json
```

---

## CLT加载流程

### 在IFSR训练中加载

**文件**: `src/training/train_ifsr.py`

```python
from circuit_tracer.transcoder.cross_layer_transcoder import load_clt

# 加载转换后的CLT
clt = load_clt(
    clt_path="/data/workspace/converted_clt_gemma2",
    feature_input_hook="hook_resid_mid",
    feature_output_hook="hook_mlp_out",
    device=device,
    dtype=torch.bfloat16,
    lazy_decoder=True,
    lazy_encoder=False,  # 需要encoder做特征提取
)

# 冻结CLT参数（IFSR训练时不更新CLT）
for param in clt.parameters():
    param.requires_grad = False
```

### 在归因分析中加载

**文件**: `src/attribution/batch_mnli_attribution.py`

```python
from circuit_tracer.transcoder.cross_layer_transcoder import load_clt

clt = load_clt(
    clt_path=CLT_PATH,
    feature_input_hook="hook_resid_mid",
    feature_output_hook="hook_mlp_out",
    device=device,
    dtype=torch.bfloat16,
    lazy_decoder=False,  # 归因需要decoder
    lazy_encoder=False,
)
```

### 关键参数说明

| 参数 | 说明 | IFSR训练 | 归因分析 |
|------|------|---------|----------|
| `feature_input_hook` | 输入hook位置 | `hook_resid_mid` | `hook_resid_mid` |
| `feature_output_hook` | 输出hook位置 | `hook_mlp_out` | `hook_mlp_out` |
| `lazy_decoder` | 延迟加载decoder | `True` | `False` |
| `lazy_encoder` | 延迟加载encoder | `False` | `False` |
| `device` | 设备 | `cuda` | `cuda` |
| `dtype` | 数据类型 | `bfloat16` | `bfloat16` |

---

## Gemma模型加载

### 在IFSR训练中

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

# 加载模型
model = AutoModelForCausalLM.from_pretrained(
    config.model_path,  # 可以是base或SFT模型
    torch_dtype=torch.bfloat16,
    device_map={"": device},  # 单GPU
    attn_implementation="eager",  # 推荐用于Gemma2
)

# 加载tokenizer
tokenizer = AutoTokenizer.from_pretrained(config.model_path)
tokenizer.padding_side = "left"  # 重要！decoder-only模型
if tokenizer.pad_token_id is None:
    tokenizer.pad_token_id = tokenizer.eos_token_id
```

### 在归因分析中（使用circuit-tracer）

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from circuit_tracer.model import ReplacementModel

# 1. 先加载HF模型和tokenizer
hf_model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.bfloat16,
    # 不使用device_map，让ReplacementModel管理
)
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
tokenizer.padding_side = "left"

# 2. 包装为ReplacementModel（集成CLT）
model = ReplacementModel.from_pretrained_and_transcoders(
    model_name="google/gemma-2-2b",  # 官方模型名
    hf_model=hf_model,               # 预加载的模型
    tokenizer=tokenizer,              # 预加载的tokenizer
    transcoder=clt,                   # 加载的CLT
    device=device,
    dtype=torch.bfloat16,
)
```

**为什么这样做**：
- 避免TransformerLens尝试从HuggingFace Hub下载
- 支持本地SFT模型（非HF Hub上的模型）
- 完全离线工作

---

## 在IFSR中使用

### 完整流程

```
1. 训练CLT (clt-training项目)
   ↓
2. 转换格式 (convert_clt.py)
   ↓
3. 归因分析 (batch_attribution.py)
   → 加载转换后的CLT
   → 分析错误边
   ↓
4. IFSR训练 (train_ifsr.py)
   → 加载转换后的CLT（冻结）
   → 加载错误边
   → 训练模型
   ↓
5. 评测 (eval_mnli.py)
   → 不需要CLT！
```

### 关键点

1. **CLT只在训练时需要**：
   - 归因分析：需要CLT提取特征
   - IFSR训练：需要CLT计算edge penalty
   - 推理评测：不需要CLT

2. **CLT始终冻结**：
   - 在IFSR训练中，CLT参数不更新
   - 只用于特征提取和penalty计算

3. **格式转换是一次性的**：
   - 训练完CLT后转换一次
   - 后续都使用转换后的格式

---

## 目录对应关系

```
训练CLT的项目:
/data/xhl/clt-training/            # sparsify框架训练代码
└── 输出: clt-gemma-2-2b-426k/     # 原始格式

转换后的CLT:
/data/workspace/converted_clt_gemma2/  # circuit-tracer格式

IFSR项目:
/data/xhl/IFSR-project/
├── src/clt/
│   ├── convert_clt.py          # 格式转换工具
│   └── load_clt.py             # 加载工具（封装）
├── src/attribution/
│   └── batch_attribution.py    # 使用CLT做归因
└── src/training/
    └── train_ifsr.py           # 使用CLT训练IFSR
```

---

## 常见问题

### Q1: 为什么不直接修改circuit-tracer支持sparsify格式？

A: 因为circuit-tracer期望的格式是其生态系统的标准格式，修改会影响其他依赖。转换脚本是一个更干净的解决方案。

### Q2: 转换会丢失信息吗？

A: 不会。转换只是改变了存储格式，所有权重和偏置都完整保留。

### Q3: 可以在IFSR项目中包含CLT训练代码吗？

A: 可以，但不推荐。原因：
- CLT训练是独立的大型系统（sparsify框架）
- 有自己的依赖和配置
- 建议作为预训练步骤，单独维护

### Q4: 如果要训练新的CLT需要什么？

```bash
# 1. 使用clt-training项目训练
cd /data/xhl/clt-training
python -m sparsify --model your-model --dataset your-data ...

# 2. 转换格式
cd /data/xhl/IFSR-project
python src/clt/convert_clt.py \
    --src /path/to/new-clt \
    --dst /path/to/converted-clt

# 3. 在IFSR中使用
python src/training/train_ifsr.py \
    --clt_path /path/to/converted-clt \
    ...
```

---

## 总结

```
┌─────────────────────────────────────────────────────────┐
│ CLT生命周期                                             │
├─────────────────────────────────────────────────────────┤
│ 1. 训练 (clt-training, sparsify格式)                   │
│    ↓                                                    │
│ 2. 格式转换 (convert_clt.py, circuit-tracer格式)      │
│    ↓                                                    │
│ 3. 归因分析 (batch_attribution.py)                     │
│    ↓                                                    │
│ 4. IFSR训练 (train_ifsr.py, CLT冻结)                   │
│    ↓                                                    │
│ 5. 推理 (eval_mnli.py, 不需要CLT)                      │
└─────────────────────────────────────────────────────────┘
```

**关键要点**：
- ✅ CLT训练代码在独立项目 (clt-training)
- ✅ 格式转换脚本在IFSR项目 (convert_clt.py)
- ✅ 转换后的CLT可直接用于归因和IFSR训练
- ✅ 推理时不需要CLT
