# 用 CLT 归因矫正模型训练 - 实现计划

## 📋 核心思想

在微调 gemma2-2b 模型时，除了标准的交叉熵损失，额外添加一个**错误边惩罚项**，抑制模型形成已知的错误激活路径。

```
总 Loss = CE Loss + λ × Edge Penalty
```

其中：
- **CE Loss**: 标准的下一个 token 预测损失
- **Edge Penalty**: 基于 CLT 归因识别的错误边的惩罚
- **λ**: 惩罚权重（超参数，建议 0.01-0.1）

---

## 🔧 技术实现

### 1. 训练流程

```python
for batch in dataloader:
    # Step 1: 标准前向传播
    outputs = model(input_ids, labels=labels)
    ce_loss = outputs.loss
    
    # Step 2: 收集中间激活（通过 hook）
    activations = collect_activations(model, input_ids)
    
    # Step 3: 通过 CLT encoder 得到特征激活
    features = clt.encode(activations)  # [batch, n_layers, d_transcoder]
    
    # Step 4: 计算错误边激活强度
    edge_penalty = compute_edge_penalty(features, error_edges)
    
    # Step 5: 总 loss 反向传播
    loss = ce_loss + lambda * edge_penalty
    loss.backward()
```

### 2. Edge Penalty 计算

对于每条错误边 `(src_feature, dst_feature)`：

```python
# 方法 1: 简单乘积
edge_activation = features[src] * features[dst]

# 方法 2: 加权（根据对比度）
edge_activation = features[src] * features[dst] * edge_weight

# 总 penalty
penalty = sum(edge_activation)
```

### 3. 关键技术点

#### A. Hook 位置选择
必须和 CLT 训练时保持一致：
- `feature_input_hook`: "hook_resid_mid"（Attention 后，MLP 前）
- `feature_output_hook`: "hook_mlp_out"（MLP 输出）

#### B. CLT API 确认
需要确认如何调用 CLT encoder：
```python
# 可能的 API（需要查 circuit-tracer 文档）
features = clt.encode(activations, layer_idx=i)
# 或
features = clt.encoders[i](activations)
```

#### C. 特征索引映射
错误边中的索引 `(src, dst)` 是全局索引：
```
global_idx = layer_idx * d_transcoder + feature_idx
```

需要正确映射到 `features[batch, layer, feature]`。

---

## 📝 实现待办清单

### ✅ 已完成
- [x] 批量归因分析（50个样本测试）
- [x] 错误边识别算法
- [x] 训练框架脚本 (`train_with_edge_penalty.py`)

### 🔄 进行中
- [ ] 批量归因分析（200个样本，运行中...）

### ⏳ 待实现

#### Phase 1: 完善训练脚本（必需）
1. **实现 MNLI DataLoader**
   - 格式化 prompt
   - Tokenization
   - 构造 labels（仅计算 "Answer:" 后的 loss）

2. **确认 CLT Encoder API**
   - 阅读 `circuit-tracer` 文档
   - 测试如何调用 encoder
   - 确认输入输出格式

3. **实现激活收集**
   - 正确的 hook 位置
   - 处理批量数据
   - 内存优化

4. **实现 EdgePenaltyLoss**
   - 正确的特征索引
   - 高效的边激活计算
   - 支持梯度反向传播（如果需要的话）

5. **添加验证逻辑**
   - 验证集评估
   - 记录准确率变化
   - Early stopping

6. **添加 Checkpoint 保存**
   - 定期保存模型
   - 保存训练状态
   - 可恢复训练

#### Phase 2: 实验优化（可选）
1. **超参数调优**
   - λ 的选择（0.01, 0.05, 0.1, 0.5）
   - 学习率调整
   - Warmup steps

2. **Penalty 变体**
   - 二值惩罚 vs 加权惩罚
   - 动态权重（训练过程中衰减）
   - 只惩罚 top-K 错误边

3. **消融实验**
   - 有/无 edge penalty 对比
   - 不同 λ 值的影响
   - 错误边数量的影响

#### Phase 3: 分析评估
1. **训练效果分析**
   - MNLI 准确率变化
   - 错误边激活频率变化
   - Loss 曲线分析

2. **归因对比**
   - 训练前后的归因图对比
   - 错误边是否真的被抑制
   - 新的错误边是否出现

---

## 🚀 快速开始（等200样本归因完成后）

### Step 1: 分析错误边

```bash
cd /data/xhl/circuit-tracer
python analyze_error_edges.py \\
    --input_dir mnli_attribution_results_200/base_validation_matched \\
    --error_threshold 0.3 \\
    --correct_threshold 0.1 \\
    --min_count 5
```

### Step 2: 测试训练脚本（TODO）

```bash
# 需要先完善脚本！
python train_with_edge_penalty.py \\
    --model_path /data/workspace/models/gemma-2-2b \\
    --clt_path /data/workspace/models/clt-gemma-2-2b-426k \\
    --error_edges_path mnli_attribution_results_200/.../error_edges.pt \\
    --output_dir ./gemma2_edge_corrected \\
    --penalty_weight 0.1 \\
    --batch_size 4 \\
    --num_epochs 3
```

### Step 3: 评估训练后的模型

```bash
# 评估准确率
python /data/xhl/Interpretable\\ Feature-Space\\ Regularization/mnli_dataset/gemma2eval/eval_gemma2_mnli_gen.py \\
    --model_name_or_path ./gemma2_edge_corrected \\
    --split validation_matched

# 重新做归因，看错误边是否减少
python batch_mnli_attribution.py \\
    --model_type sft \\  # 现在是微调后的模型
    --max_samples 200
```

---

## 💡 关键挑战与解决方案

### 挑战 1: 训练速度
**问题**: 每个 batch 都要计算特征激活和错误边，可能很慢。

**解决方案**:
1. 使用 `torch.no_grad()` 计算特征（不需要对 CLT 反向传播）
2. 只在部分 step 计算 penalty（例如每 5 步一次）
3. 减少 `max_feature_nodes`
4. 使用更大的 batch size + 梯度累积

### 挑战 2: 特征索引
**问题**: 错误边的索引可能是归因图中的节点索引，不一定直接对应特征索引。

**解决方案**:
1. 检查 `active_features` 的格式
2. 建立索引映射表
3. 或者重新定义错误边（使用 (layer, feature) 元组）

### 挑战 3: 过度惩罚
**问题**: 如果 λ 太大，模型可能过度抑制所有特征，导致性能下降。

**解决方案**:
1. 从小的 λ 开始（0.01）
2. 监控验证集准确率
3. 如果准确率下降，降低 λ 或停止训练

---

## 📚 参考资料

- **circuit-tracer 文档**: `/data/xhl/circuit-tracer/README.md`
- **CLT 代码**: `/data/xhl/circuit-tracer/circuit_tracer/transcoder/cross_layer_transcoder.py`
- **归因代码**: `/data/xhl/circuit-tracer/circuit_tracer/attribution/attribute.py`
- **MNLI 评估**: `/data/xhl/Interpretable Feature-Space Regularization/mnli_dataset/gemma2eval/`

---

## 🎯 预期效果

如果一切顺利，我们期望看到：

1. **训练过程中**:
   - CE loss 正常下降
   - Edge penalty 逐渐减小（错误边被抑制）
   - 验证集准确率提升

2. **训练后**:
   - MNLI 准确率提升 5-10%
   - 错误边激活频率显著降低
   - 归因图更"干净"（错误路径更少）

3. **副作用监控**:
   - 确保模型没有"overfitting"到特定错误边
   - 确保没有出现新的错误边
   - 确保模型在其他任务上的泛化能力不受影响
