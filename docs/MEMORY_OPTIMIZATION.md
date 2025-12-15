# CLT训练显存优化完整指南

## 🎯 快速查询表

| 可用显存 | 推荐配置 | 可训练层数 | 预计时间 |
|---------|---------|-----------|----------|
| 80GB+ | adam, EF=64, BS=2 | 8层 | 6-8h |
| 40-80GB | **adam8, EF=64, BS=1** ⭐ | **8层** | **8-10h** |
| 20-40GB | signum, EF=64, BS=1 | 4-8层 | 10-12h |
| <20GB | signum, EF=32, BS=1 | 2-4层 | 5-8h |

## 🔧 优化技术栈

### 1. 优化器选择（最重要！）

```bash
# 标准Adam: 3.6GB optimizer state
--optimizer adam

# Adam8bit: 1.8GB optimizer state (节省50%)
--optimizer adam8  # ⭐ 推荐

# SignSGD: 1.2GB optimizer state (节省67%)
--optimizer signum  # 极限情况
```

### 2. 环境变量

```bash
# 必须设置
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# 可选（减少碎片）
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128,expandable_segments:True
```

### 3. Batch配置

```bash
# 小batch + 大梯度累积
--batch-size 1 \
--gradient-accumulation-steps 8  # effective_batch = 8
```

### 4. 层数选择

```bash
# 全部8层（推荐）
--layers 18..25

# 减少到4层（显存不足时）
--layers 21..25

# 只训练2层（快速测试）
--layers 24..25
```

## 📊 显存分解

### CLT参数大小

```python
# 单层CLT参数
d_in = 2304
num_latents = 16384
n_targets = 26

W_enc: d_in × num_latents = 2304 × 16384 ≈ 38M 参数
W_dec: num_latents × n_targets × d_in = 16384 × 26 × 2304 ≈ 980M 参数
b_enc: num_latents = 16384
b_dec: d_in = 2304

单层总计: ~1018M 参数 ≈ 4GB (fp32) 或 2GB (bf16)

8层总计: ~8144M 参数 ≈ 32GB (fp32) 或 16GB (bf16)
```

### 优化器状态大小

```
Adam (每个参数需要3份副本):
  - 参数本身: 16GB (bf16)
  - Momentum: 16GB
  - Variance: 16GB
  总计: 48GB

Adam8bit:
  - 参数本身: 16GB (bf16)
  - Momentum: 2GB (int8)
  - Variance: 2GB (int8)
  总计: 20GB (节省28GB!)

SignSGD:
  - 参数本身: 16GB (bf16)
  - Momentum平均: 16GB
  总计: 32GB
```

### 激活值大小

```
batch_size=1, seq_len=512:
  - Forward activations: ~5GB
  - Backward gradients: ~5GB
  总计: ~10GB

batch_size=2:
  总计: ~20GB
```

### 总显存需求

```
配置1 (adam, 8层, BS=1):
  模型: 5GB
  CLT参数: 16GB
  优化器: 48GB
  激活: 10GB
  ────────────
  总计: 79GB ❌ (可能OOM)

配置2 (adam8, 8层, BS=1): ⭐ 推荐
  模型: 5GB
  CLT参数: 16GB
  优化器: 20GB
  激活: 10GB
  ────────────
  总计: 51GB ✅

配置3 (signum, 4层, BS=1):
  模型: 5GB
  CLT参数: 8GB
  优化器: 16GB
  激活: 10GB
  ────────────
  总计: 39GB ✅
```

## 🛠️ 实战技巧

### 技巧1: 逐步降级

```bash
# 第一次尝试
--optimizer adam --layers 18..25

# OOM? 降级到adam8
--optimizer adam8 --layers 18..25

# 还OOM? 降级到signum
--optimizer signum --layers 18..25

# 还OOM? 减少层数
--optimizer signum --layers 21..25
```

### 技巧2: 监控显存

```bash
# 训练前检查
nvidia-smi

# 训练中监控
watch -n 1 nvidia-smi

# 记录峰值显存
nvidia-smi --query-gpu=memory.used --format=csv -l 1 > memory_log.csv
```

### 技巧3: 渐进式训练

```bash
# 先在小数据上测试
--max-steps 1000 \
--dataset ./data/small_test_set

# 确认不OOM后，再全量训练
--max-steps 100000 \
--dataset ./data/full_dataset
```

## 🎓 原理深入

### Adam8bit量化原理

```python
# Block-wise量化
def quantize_blockwise(tensor, block_size=256):
    """
    将tensor分块量化为int8
    
    Args:
        tensor: [N] float32 tensor
        block_size: 块大小
    
    Returns:
        quantized: [N] int8 tensor
        scales: [N/block_size] float32 scales
    """
    num_blocks = (len(tensor) + block_size - 1) // block_size
    quantized = torch.zeros_like(tensor, dtype=torch.int8)
    scales = torch.zeros(num_blocks, dtype=torch.float32)
    
    for i in range(num_blocks):
        start = i * block_size
        end = min((i+1) * block_size, len(tensor))
        block = tensor[start:end]
        
        # 计算scale
        scale = block.abs().max() / 127.0
        scales[i] = scale
        
        # 量化
        quantized[start:end] = (block / scale).round().clamp(-128, 127).to(torch.int8)
    
    return quantized, scales

# 内存节省
原始: N × 4 bytes (float32)
量化: N × 1 byte (int8) + (N/256) × 4 bytes (scales)
节省: ~75%
```

### SignSGD原理

```python
# Sign gradient descent
def sign_sgd_step(param, grad, lr):
    """
    只使用梯度方向，忽略大小
    
    优点:
    - 不受梯度scale影响
    - 天然梯度裁剪
    - 内存极低
    """
    update = torch.sign(grad)  # +1 or -1
    param.data = param.data - lr * update

# Schedule-Free增强
# 维护momentum平均，无需手动学习率调度
y = momentum * y + (1 - momentum) * param
```

## 📦 最终推荐

### 标准配置（我们使用的）

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

python -m sparsify \
    --optimizer adam8 \           # 🔑 8-bit Adam
    --layers 18..25 \             # 8层
    --num-latents 16384 \         # 保持原维度
    --n-targets 26 \
    --expansion-factor 64 \       # 内存优化
    --batch-size 1 \
    --gradient-accumulation-steps 4 \
    --learning-rate 3e-4

显存: ~45GB
时间: ~8-10小时
质量: 优秀 ✅
```

### 显存受限配置

```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

python -m sparsify \
    --optimizer signum \          # 🔑 SignSGD
    --layers 18..25 \             # 仍可8层
    --num-latents 16384 \
    --expansion-factor 64 \
    --batch-size 1 \
    --gradient-accumulation-steps 8

显存: ~30GB
时间: ~10-12小时
质量: 良好 ✅
```

---

**记住**: adam8是最佳选择，在性能和显存之间达到完美平衡！🎯
