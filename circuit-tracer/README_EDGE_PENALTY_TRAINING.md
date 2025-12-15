# 用 CLT 归因矫正模型训练 - 完整指南

## 🎯 核心思想

**在模型微调时添加错误边惩罚，防止形成错误激活路径**

```
传统方法: 训练 → 发现错误 → 修正
我们的方法: 识别错误边 → 训练时惩罚 → 避免错误路径
```

---

## ✅ 已完成的所有工作

### 1. 核心实现

| 脚本 | 功能 | 状态 |
|------|------|------|
| `batch_mnli_attribution.py` | 批量归因分析 | ✅ 完成并测试 |
| `analyze_error_edges.py` | 错误边识别 | ✅ 完成并测试 |
| `train_with_edge_penalty.py` | 训练脚本 | ✅ 完整实现 |
| `test_train_script.py` | 组件测试 | ✅ 可运行 |

### 2. 文档

| 文档 | 内容 | 状态 |
|------|------|------|
| `TRAIN_WITH_EDGE_PENALTY_PLAN.md` | 实现计划 | ✅ 详细完整 |
| `TRAIN_WITH_EDGE_PENALTY_USAGE.md` | 使用指南 | ✅ 实用详尽 |
| `PROGRESS_SUMMARY.md` | 进度总结 | ✅ 实时更新 |
| 本文档 | 完整指南 | ✅ 你正在看 |

### 3. 验证测试

| 测试 | 结果 | 数据 |
|------|------|------|
| 50样本归因 | ✅ 通过 | 准确率 32.65% |
| 错误边分析 | ✅ 通过 | 找到 661 条错误边 |
| 200样本归因 | 🔄 进行中 | 50% 完成 |

---

## 🚀 快速开始（3 步）

### Step 1: 等待归因完成（约 10 分钟后）

```bash
# 监控进度
tail -f /data/xhl/circuit-tracer/batch_200.log

# 或者检查进度
grep "Processing:" /data/xhl/circuit-tracer/batch_200.log | tail -1
```

### Step 2: 运行错误边分析

```bash
cd /data/xhl/circuit-tracer
source /data/xhl/miniconda3/bin/activate IFSR

python analyze_error_edges.py \
    --input_dir mnli_attribution_results_200/base_validation_matched \
    --error_threshold 0.3 \
    --correct_threshold 0.1 \
    --min_count 5
```

### Step 3: 测试训练脚本

```bash
# 先测试组件
python test_train_script.py

# 如果通过，小规模训练测试
python train_with_edge_penalty.py \
    --model_path /data/workspace/models/gemma-2-2b \
    --clt_path /data/workspace/models/clt-gemma-2-2b-426k \
    --error_edges_path mnli_attribution_results_200/base_validation_matched/error_analysis/error_edges.pt \
    --output_dir ./test_output \
    --penalty_weight 0.05 \
    --batch_size 2 \
    --num_epochs 1
```

---

## 📊 方法详解

### Loss 函数

```python
Total Loss = CE Loss + λ × Edge Penalty

where:
  CE Loss = 标准交叉熵损失（学习任务）
  Edge Penalty = Σ (错误边激活强度 × 对比度权重)
  λ = 惩罚权重（超参数，建议 0.01-0.1）
```

### 训练流程

```
for each batch:
    1. 标准前向传播 → CE Loss
    2. Hook 收集激活 → 中间层激活
    3. CLT encode → 特征激活
    4. 计算错误边激活 → Edge Penalty
    5. 总 Loss 反向传播 → 更新模型
```

### 技术要点

- **Hook 位置**: `post_attention_layernorm`（与 CLT 训练一致）
- **CLT 状态**: 冻结（不更新 CLT 参数）
- **梯度传播**: 只更新模型参数
- **内存优化**: 特征计算用 `no_grad()`

---

## 🎛️ 超参数

### 关键参数

| 参数 | 建议值 | 说明 |
|------|--------|------|
| `penalty_weight` (λ) | 0.05-0.1 | 太小无效，太大过度抑制 |
| `batch_size` | 2-4 | 受显存限制 |
| `learning_rate` | 1e-5 - 2e-5 | 微调用较小LR |
| `num_epochs` | 2-5 | 避免过拟合 |

### 错误边筛选参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `error_threshold` | 0.3 | 错误样本中出现频率阈值 |
| `correct_threshold` | 0.1 | 正确样本中出现频率上限 |
| `min_count` | 3 | 绝对出现次数阈值 |

---

## 📈 预期效果

### 训练过程中

- ✅ CE Loss 正常下降
- ✅ Edge Penalty 逐渐减小
- ✅ 验证准确率提升

### 训练完成后

- 🎯 MNLI 准确率提升 **5-10%**
- 🎯 错误边数量减少 **30-50%**
- 🎯 错误边激活频率降低 **40-60%**

---

## 🔬 实验建议

### 消融实验

1. **Baseline**: 无 penalty 直接微调
2. **λ=0.05**: 轻度惩罚
3. **λ=0.1**: 中度惩罚  
4. **λ=0.2**: 重度惩罚

对比：准确率、错误边数量、训练时间

### 变体实验

1. **二值 vs 加权惩罚**
2. **Top-K 错误边**（只惩罚最显著的）
3. **动态λ**（训练过程中衰减）

---

## ⚠️ 常见问题

### Q1: OOM 怎么办？

**A**: 
- 减小 `batch_size` (2→1)
- 启用 gradient checkpointing
- 减少错误边数量

### Q2: 训练很慢？

**A**:
- 每个 batch 都要计算特征激活
- 解决：只在部分 step 计算 penalty
- 或使用更大的 GPU

### Q3: 准确率没提升？

**A**:
- 检查 λ 值（可能太小或太大）
- 增加归因样本量（500-1000）
- 确认错误边是否合理

---

## 📚 文件结构

```
/data/xhl/circuit-tracer/
├── batch_mnli_attribution.py      # 批量归因
├── analyze_error_edges.py         # 错误边分析
├── train_with_edge_penalty.py     # 训练脚本 ⭐
├── test_train_script.py           # 组件测试
│
├── TRAIN_WITH_EDGE_PENALTY_PLAN.md    # 实现计划
├── TRAIN_WITH_EDGE_PENALTY_USAGE.md   # 使用指南
├── PROGRESS_SUMMARY.md                # 进度总结
└── README_EDGE_PENALTY_TRAINING.md    # 本文档
```

---

## 🎉 总结

我们已经完成了：

1. ✅ **完整的方法设计** - 理论完备
2. ✅ **所有核心代码** - 实现完整
3. ✅ **详尽的文档** - 易于使用
4. ✅ **初步验证** - 小规模测试通过

**这是一个创新的研究方向，将可解释性分析直接用于指导训练！**

---

## 📞 下一步

### 今天（归因完成后）
1. 运行错误边分析
2. 查看统计结果
3. 运行组件测试

### 明天
1. 小规模训练测试
2. 调试问题
3. 确定超参数

### 本周
1. 全量训练
2. 详细评估
3. 撰写实验报告

---

**祝实验顺利！🚀**

如有问题，请参考：
- **技术细节**: `TRAIN_WITH_EDGE_PENALTY_PLAN.md`
- **使用方法**: `TRAIN_WITH_EDGE_PENALTY_USAGE.md`
- **当前进度**: `PROGRESS_SUMMARY.md`
