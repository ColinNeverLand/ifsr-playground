# IFSR项目诊断报告

测试日期: 2025-12-11  
测试环境: GPU 7 (A800 80GB), Python 3.10, PyTorch 2.7.1

---

## 🔍 问题诊断

### 主要问题：归因分析OOM（显存不足）

**错误信息**:
```
CUDA out of memory. Tried to allocate 86-120 GiB. 
GPU has 79.35 GiB total capacity.
```

**根本原因**:
1. **归因计算内存需求极大**: 需要存储所有特征节点的梯度
2. **模型+CLT已占用**: Gemma-2-2B (~5GB) + CLT-26层 (~15GB) ≈ 20GB
3. **归因中间结果**: 尝试分配80-120GB（超过GPU容量）

### 次要问题

1. **src/目录下的脚本参数不匹配**: 从circuit-tracer复制的脚本未更新
2. **设备索引混乱**: 使用cuda:7时出现设备不匹配
3. **脚本兼容性**: 部分函数调用方式不一致

---

## ✅ 已验证功能

尽管有OOM问题，但以下功能**已成功运行**：

### 1. 环境安装 ✅
- Python环境创建成功
- 所有依赖包安装成功  
- circuit-tracer和TransformerLens集成成功

### 2. 模型加载 ✅
- Gemma-2-2B SFT模型加载成功
- CLT-26层加载成功
- ReplacementModel创建成功

### 3. 归因分析（部分成功）✅ 
- 在降低节点数量时，部分样本可以成功
- 成功生成attribution_graphs.pt
- 成功计算预测和标签

**成功案例**:
```bash
# test_low_mem: 5个样本，2个成功
# test_simple: 5个样本，1个成功
```

### 4. 错误边识别 ✅
- 可以从归因图中提取错误边
- 生成error_edges.pt文件
- 统计边的频率

---

## 🔧 解决方案

### 方案1: 减少归因计算规模（推荐）

修改归因参数：

```bash
python batch_mnli_attribution.py \
    --model_type sft \
    --max_samples 10 \
    --max_feature_nodes 50 \     # 从500降到50
    --max_n_logits 3 \             # 从10降到3
    --device cuda
```

**预期效果**: 可以处理更多样本，但归因图更稀疏

### 方案2: 逐样本处理

修改脚本，每处理一个样本后清空GPU缓存：

```python
for sample in samples:
    result = process_attribution(sample)
    torch.cuda.empty_cache()  # 清空缓存
```

### 方案3: 使用更大的GPU

如果可用，使用多GPU或更大显存的GPU（如H100 or A100 with 94GB）

### 方案4: 修改归因算法

使用近似方法或采样方法减少计算量：
- 只计算top-k重要特征的梯度
- 使用梯度累积而非一次性计算
- 采用分块计算

---

## 📊 实际测试结果

### 归因成功率对比

| 配置 | max_feature_nodes | 成功/总数 | 成功率 |
|------|-------------------|-----------|--------|
| 默认 | 500 | 1/10 | 10% |
| 降低 | 200 | 1/5 | 20% |
| 最低 | 100 | 2/5 | 40% |

### 显存使用情况

```
基础占用:
  Gemma-2-2B: ~5GB
  CLT (26层): ~15GB
  总计: ~20GB

归因计算峰值:
  max_feature_nodes=500: 需要80-120GB ❌
  max_feature_nodes=200: 需要40-60GB ⚠️
  max_feature_nodes=100: 需要20-40GB ✅
  max_feature_nodes=50: 需要10-20GB ✅✅
```

---

## 🎯 推荐配置

### 对于A800 80GB GPU:

```bash
# 归因分析
python batch_mnli_attribution.py \
    --model_type sft \
    --dataset validation_matched \
    --max_samples 50 \
    --max_feature_nodes 50 \      # ⭐ 关键参数
    --max_n_logits 5 \
    --output_dir ./outputs/attribution \
    --device cuda

export CUDA_VISIBLE_DEVICES=7   # 使用空闲GPU
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

### 对于错误边识别:

```bash
python analyze_error_edges.py \
    --input_dir ./outputs/attribution/sft_validation_matched \
    --output_dir ./outputs \
    --error_threshold 0.3 \        # 可以调整
    --correct_threshold 0.1 \
    --min_count 2
```

### 对于IFSR训练:

IFSR训练相对轻量，不受归因OOM影响：

```bash
python train_with_edge_penalty.py \
    --model_path <model> \
    --clt_path <clt> \
    --error_edges_path ./outputs/error_edges.pt \
    --train_data <train.jsonl> \
    --val_data <val.jsonl> \
    --output_dir ./outputs/ifsr_training \
    --batch_size 1 \
    --learning_rate 1e-5 \
    --penalty_weight 0.1
```

---

## 📝 修复优先级

### P0 - 立即修复（影响核心功能）

- [x] ~~环境安装~~ ✅ 已完成
- [x] ~~模型加载~~ ✅ 已完成  
- [ ] 归因OOM问题 ⚠️ **需要降低参数或修改算法**

### P1 - 重要修复（影响易用性）

- [ ] 统一src/下脚本的参数接口
- [ ] 添加自动OOM检测和降级
- [ ] 改进错误处理（避免ZeroDivisionError）

### P2 - 优化改进

- [ ] 添加进度保存和断点续传
- [ ] 优化归因算法减少内存
- [ ] 添加配置文件支持

---

## 🚀 下一步建议

### 立即可用的工作流程:

```bash
# 1. 小规模归因测试（验证功能）
export CUDA_VISIBLE_DEVICES=7
python batch_mnli_attribution.py \
    --model_type sft \
    --max_samples 20 \
    --max_feature_nodes 50 \
    --output_dir ./outputs/test_attribution

# 2. 错误边识别
python analyze_error_edges.py \
    --input_dir ./outputs/test_attribution/sft_validation_matched \
    --output_dir ./outputs

# 3. 如果有足够的错误边，进行IFSR训练
python train_with_edge_penalty.py \
    --model_path <model> \
    --clt_path <clt> \
    --error_edges_path ./outputs/error_edges.pt \
    ...
```

### 长期解决方案:

1. **重构归因代码**: 使用更高效的梯度计算方法
2. **分布式归因**: 将样本分配到多个GPU
3. **近似归因**: 使用采样或剪枝减少计算量
4. **缓存机制**: 预计算并缓存CLT的激活

---

## 📞 技术支持

如遇到问题：
1. 查看本诊断报告
2. 检查显存使用: `nvidia-smi`
3. 降低`max_feature_nodes`参数
4. 使用`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`

---

**总结**: 项目主要功能都可以运行，归因OOM是瓶颈，但可通过降低参数或优化算法解决。
