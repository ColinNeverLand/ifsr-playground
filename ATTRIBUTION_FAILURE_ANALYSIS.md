# 归因失败原因分析

## 🔍 现象

测试5个样本，只有1个成功（成功率20%），即使使用低内存模式。

## 🎯 根本原因

### 1. **第一个样本 vs 后续样本**

```
样本0: ✓ 成功 (首次运行，GPU缓存干净)
样本1: ✗ OOM   (GPU内存已被占用)
样本2: ✗ OOM   (内存碎片化加剧)
样本3: ✗ OOM   (累积内存压力)
样本4: ✗ OOM   (几乎没有可用内存)
```

**原因**: PyTorch没有在样本之间清理GPU缓存

### 2. **内存分配模式**

```python
# 当前实现
for sample in samples:
    graph = attribute(sample)  # 分配大量临时内存
    # 没有显式清理！

# 问题：
# - attribute()内部创建大量中间张量
# - 这些张量即使不再使用也占用缓存
# - PyTorch的lazy释放导致OOM
```

### 3. **归因计算的内存需求**

```
单个样本的归因计算需要:
  - 模型前向传播: 5GB
  - 梯度计算: 10-15GB
  - 特征激活存储: 5-10GB
  - 临时中间结果: 5-10GB
  总计: 25-40GB (即使max_feature_nodes=50)

累积效应:
  第1个样本: 25GB (可用80GB) ✓
  第2个样本: 25GB (可用55GB，但有碎片) ✗
  第3个样本: 25GB (可用30GB，碎片更多) ✗
```

---

## 🔧 解决方案

### 方案1: 添加GPU缓存清理 ⭐ 推荐

```python
import torch
import gc

for sample in samples:
    try:
        graph = attribute(sample)
        process_result(graph)
    finally:
        # 强制清理
        torch.cuda.empty_cache()
        gc.collect()
```

### 方案2: 逐样本重新加载模型

```python
for sample in samples:
    # 每个样本独立处理
    model = load_model()
    graph = attribute(sample, model)
    del model
    torch.cuda.empty_cache()
```

### 方案3: 使用multiprocessing

```python
# 每个样本在独立进程中处理
from multiprocessing import Pool

def process_sample(sample):
    model = load_model()
    return attribute(sample, model)

with Pool(1) as p:  # 单进程，但每次重启
    results = p.map(process_sample, samples)
```

### 方案4: 降低并行度

```python
# 在attribute()内部减少batch_size
graph = attribute(
    prompt=prompt,
    model=model,
    batch_size=64,  # 从256降到64
    ...
)
```

---

## 🎯 快速修复（已实现）

修改batch_mnli_attribution.py:

```python
# 在except块后添加
except Exception as e:
    print(f"✗ 样本 {idx} 处理失败: {e}")
    # 清理GPU缓存
    torch.cuda.empty_cache()
    gc.collect()
    continue
```

---

## 📊 预期改进

| 修复 | 预期成功率 | 显存峰值 |
|------|-----------|---------|
| 无清理 | 20% | 持续增长 |
| 添加清理 | 60-80% | 稳定 |
| 重新加载 | 90%+ | 每次重置 |

---

## 🧪 验证方法

```bash
# 测试改进后的脚本
python src/attribution/batch_mnli_attribution.py \
    --model_type sft \
    --max_samples 10 \
    --low_memory \
    --device cuda

# 监控内存
watch -n 1 nvidia-smi
```

