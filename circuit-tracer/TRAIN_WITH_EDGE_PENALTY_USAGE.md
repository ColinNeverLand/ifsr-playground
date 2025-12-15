# 使用 CLT 归因矫正模型训练 - 使用指南

## ✅ 已完成的功能

1. **EdgePenaltyLoss** - 错误边惩罚计算
2. **CLT Encoder 集成** - 正确调用 CLT API 获取特征激活
3. **Hook 机制** - 收集模型中间激活（与 CLT 训练一致）
4. **MNLI DataLoader** - 完整的数据加载和批处理
5. **训练循环** - 包含 CE Loss + Edge Penalty
6. **验证和保存** - checkpoint 和最佳模型保存

## 🚀 快速开始

### 1. 等待归因完成

首先确保 200 样本的归因分析完成：

```bash
# 检查进度
tail -f /data/xhl/circuit-tracer/batch_200.log

# 当完成后，运行错误边分析
cd /data/xhl/circuit-tracer
python analyze_error_edges.py \
    --input_dir mnli_attribution_results_200/base_validation_matched \
    --error_threshold 0.3 \
    --correct_threshold 0.1 \
    --min_count 5
```

### 2. 测试训练脚本（小规模）

建议先用小规模数据测试脚本是否能正常运行：

```bash
cd /data/xhl/circuit-tracer
source /data/xhl/miniconda3/bin/activate IFSR

# 创建测试数据（只用前 100 条）
head -100 /data/xhl/Interpretable\ Feature-Space\ Regularization/mnli_dataset/train.jsonl > /tmp/train_small.jsonl

# 测试训练（1个epoch，小batch）
python train_with_edge_penalty.py \
    --model_path /data/workspace/models/gemma-2-2b \
    --clt_path /data/workspace/models/clt-gemma-2-2b-426k \
    --error_edges_path mnli_attribution_results_200/base_validation_matched/error_analysis/error_edges.pt \
    --output_dir ./test_output \
    --penalty_weight 0.05 \
    --batch_size 2 \
    --num_epochs 1 \
    --learning_rate 1e-5
```

### 3. 正式训练

如果测试成功，可以开始正式训练：

```bash
# 使用多卡并行（如果可用）
CUDA_VISIBLE_DEVICES=0,1,2,3 python train_with_edge_penalty.py \
    --model_path /data/workspace/models/gemma-2-2b \
    --clt_path /data/workspace/models/clt-gemma-2-2b-426k \
    --error_edges_path mnli_attribution_results_200/base_validation_matched/error_analysis/error_edges.pt \
    --output_dir ./gemma2_edge_corrected \
    --penalty_weight 0.1 \
    --batch_size 4 \
    --num_epochs 3 \
    --learning_rate 2e-5
```

## 📊 超参数说明

### 关键超参数

- **`penalty_weight` (λ)**: 错误边惩罚的权重
  - 建议范围: 0.01 - 0.5
  - 太小: 惩罚效果不明显
  - 太大: 可能过度抑制特征，降低整体性能
  - 推荐从 0.05 开始，逐步调整

- **`batch_size`**: 批大小
  - 建议: 2-8（取决于显存）
  - 注意: 每个 batch 都要计算特征激活，比较消耗显存

- **`learning_rate`**: 学习率
  - 建议: 1e-5 - 5e-5
  - 因为是微调，需要较小的学习率

- **`num_epochs`**: 训练轮数
  - 建议: 2-5
  - 过多可能导致 overfitting

### 错误边筛选参数

在 `analyze_error_edges.py` 中：

- **`error_threshold`**: 错误样本中边出现的最低频率（default: 0.3）
- **`correct_threshold`**: 正确样本中边出现的最高频率（default: 0.1）
- **`min_count`**: 边至少出现的绝对次数（default: 3）

调整这些参数可以控制错误边的数量和质量。

## 🔍 训练监控

### 1. 查看训练日志

```bash
# 实时查看
tail -f train.log

# 查看关键指标
grep "Train - Loss" train.log
grep "Val - Loss" train.log
```

### 2. 期望看到的指标变化

- **CE Loss**: 应该正常下降
- **Edge Penalty**: 应该逐渐减小（说明错误边被抑制）
- **Val Accuracy**: 应该提升或保持稳定

### 3. 警告信号

- Edge Penalty 不下降 → λ 可能太小
- Val Accuracy 下降 → λ 可能太大，过度抑制
- CE Loss 不下降 → 学习率可能有问题

## 📈 评估训练效果

### 1. 评估 MNLI 准确率

```bash
python /data/xhl/Interpretable\ Feature-Space\ Regularization/mnli_dataset/gemma2eval/eval_gemma2_mnli_gen.py \
    --model_name_or_path ./gemma2_edge_corrected/best_model \
    --split validation_matched
```

### 2. 重新做归因分析

```bash
# 用训练后的模型重新做归因
python batch_mnli_attribution.py \
    --model_type base \  # 虽然是 base path，但会加载你的模型
    --model_path ./gemma2_edge_corrected/best_model \
    --max_samples 200 \
    --output_dir mnli_attribution_results_after_training

# 对比错误边数量
python analyze_error_edges.py \
    --input_dir mnli_attribution_results_after_training/base_validation_matched
```

### 3. 对比分析

对比训练前后：
- 错误边数量（应该减少）
- 错误边激活频率（应该降低）
- 模型准确率（应该提升）

## 🐛 常见问题

### 1. OOM (Out of Memory)

**症状**: CUDA out of memory

**解决方案**:
- 减小 `batch_size`（从 4 降到 2 或 1）
- 减小 `max_feature_nodes`（在归因时）
- 使用 gradient checkpointing:
  ```python
  model.gradient_checkpointing_enable()
  ```

### 2. 训练很慢

**原因**: 每个 batch 都要计算特征激活

**解决方案**:
- 只在部分 step 计算 penalty（修改代码，每 N 步计算一次）
- 使用更大的 GPU
- 减少错误边数量（提高 `error_threshold`）

### 3. Edge Penalty 始终很大

**原因**: 特征索引可能有问题

**检查**:
```python
# 在训练脚本中添加调试输出
print(f"Features shape: {features.shape}")
print(f"Edge src range: {edge_penalty_loss.edge_src.min()}-{edge_penalty_loss.edge_src.max()}")
print(f"Features flat shape: {features_flat.shape}")
```

### 4. 准确率没有提升

**可能原因**:
- λ 太小，惩罚不够
- λ 太大，过度抑制
- 错误边识别不准确（样本量太小）
- 学习率不合适

**建议**:
- 尝试不同的 λ 值（0.01, 0.05, 0.1, 0.2）
- 增加归因样本量（500-1000）
- 检查错误边的合理性

## 📝 代码说明

### EdgePenaltyLoss 工作原理

```python
# 1. 收集中间激活（通过 hook）
activations = collect_activations_via_hooks(model, input_ids)

# 2. CLT encoder 编码
features = clt.encode(activations)  # [batch, n_layers, d_transcoder]

# 3. 计算错误边激活
for each error_edge (src, dst):
    edge_activation = features[src] * features[dst]

# 4. 加权求和
penalty = sum(edge_activation * edge_weight)
```

### Hook 位置

```python
# hook 注册在 post_attention_layernorm
# 对应 CLT 的 feature_input_hook = "hook_resid_mid"
layer.post_attention_layernorm.register_forward_hook(...)
```

这确保了特征激活的计算与 CLT 训练时一致。

## 🎯 预期效果

如果一切顺利：

### 短期效果（训练过程中）
- CE Loss 正常下降
- Edge Penalty 逐渐减小
- 验证集准确率提升 2-5%

### 长期效果（训练完成后）
- MNLI 准确率提升 5-10%
- 错误边数量减少 30-50%
- 归因图更"干净"

### 副作用监控
- 确保其他任务性能不受影响
- 确保没有过拟合到特定错误边
- 确保模型泛化能力不下降

## 📚 相关文件

- **训练脚本**: `/data/xhl/circuit-tracer/train_with_edge_penalty.py`
- **归因脚本**: `/data/xhl/circuit-tracer/batch_mnli_attribution.py`
- **分析脚本**: `/data/xhl/circuit-tracer/analyze_error_edges.py`
- **实现计划**: `/data/xhl/circuit-tracer/TRAIN_WITH_EDGE_PENALTY_PLAN.md`

## 🔬 实验建议

### 消融实验

1. **Baseline**: 不使用 edge penalty 直接微调
2. **Exp1**: penalty_weight = 0.05
3. **Exp2**: penalty_weight = 0.1
4. **Exp3**: penalty_weight = 0.2

对比各个版本的：
- MNLI 准确率
- 错误边数量
- 训练时间

### 变体实验

1. **二值惩罚 vs 加权惩罚**
   ```python
   EdgePenaltyLoss(..., penalty_type="binary")  # vs "weighted"
   ```

2. **Top-K 错误边**
   - 只惩罚最显著的 K 条错误边
   - 减少计算开销

3. **动态权重**
   - λ 在训练过程中逐渐衰减
   - 前期强惩罚，后期弱惩罚

---

**祝训练顺利！有问题随时查阅这份文档。** 🎉
