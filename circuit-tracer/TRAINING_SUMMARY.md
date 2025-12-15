# IFSR Gemma2 训练总结

生成时间: 2024-12-09 19:35

## 🎯 训练目标

使用 CLT 归因识别的错误边来矫正 Gemma2-2b 模型在 MNLI 任务上的行为。

---

## 🔬 两个训练任务

### **任务1: IFSR v1.0 Full - 全量训练集版本**

**配置**:
- **输出目录**: `/data/xhl/circuit-tracer/gemma2-ifsr-v1-full`
- **训练数据**: 5,000 条 MNLI 训练样本
- **错误边数**: 2,105 条
- **GPU**: 0, 1
- **超参数**:
  - Penalty Weight (λ): 0.1
  - Batch Size: 4
  - Gradient Accumulation: 2
  - Epochs: 2
  - Learning Rate: 2e-5

**方法**:
- 对所有训练样本施加全局错误边惩罚
- Loss = CE Loss + 0.1 × Edge Penalty

**优点**:
- ✅ 数据量充足
- ✅ 泛化能力强

**缺点**:
- ⚠️ 可能会影响少数正确样本

---

### **任务2: IFSR v1.0 200-only - 测试数据版本**

**配置**:
- **输出目录**: `/data/xhl/circuit-tracer/gemma2-ifsr-v1-200only`
- **训练数据**: 125 条错误样本（从200条测试数据中筛选）
- **错误边数**: 2,105 条
- **GPU**: 2
- **超参数**:
  - Penalty Weight (λ): 0.1
  - Batch Size: 8
  - Gradient Accumulation: 1
  - Epochs: 10
  - Learning Rate: 1e-5

**方法**:
- 只用已知的错误样本训练
- 100% 确保不会惩罚到正确样本

**优点**:
- ✅ 精确，不影响正确样本
- ✅ 数据和归因完全对应

**缺点**:
- ⚠️ 数据量很小（125条）
- ⚠️ 可能过拟合

---

## 📊 初始训练指标

### 任务1 (全量版本)
```
Step 0-10:
  - Loss: 6.52 → 6.34 → 5.73 → 5.13
  - CE Loss: 4.15 → 3.85 → 3.14 → 2.60
  - Penalty: 23.72 → 24.89 → 25.89 → 25.37

Step 170:
  - Loss: 3.56
  - CE Loss: 1.07
  - Penalty: 24.89
```

**趋势**: CE Loss 快速下降，Penalty 相对稳定 ✅

### 任务2 (200条版本)
```
Epoch 1:
  - Loss: 7.26 → 4.62 → 4.12
  - CE Loss: 5.48 → 2.64 → 2.15
  - Penalty: 17.76 → 19.88 → 19.63
```

**趋势**: CE Loss 快速下降，Penalty 略有上升 ✅

---

## 🔍 监控命令

### 快速查看两个任务
```bash
bash /data/xhl/circuit-tracer/monitor_training.sh
```

### 详细日志
```bash
# 任务1
tail -f /data/xhl/circuit-tracer/gemma2-ifsr-v1-full/train.log

# 任务2
tail -f /data/xhl/circuit-tracer/gemma2-ifsr-v1-200only/train.log
```

### 检查GPU使用
```bash
nvidia-smi
watch -n 5 nvidia-smi
```

---

## ⏱️ 预计完成时间

### 任务1 (全量版本)
- **当前进度**: ~14% (Step 174/1250)
- **每步时间**: ~0.2秒
- **预计剩余**: ~3-4分钟/epoch
- **总预计**: ~6-8分钟完成（2 epochs）

### 任务2 (200条版本)
- **当前进度**: Epoch 1 完成，正在验证
- **每epoch时间**: ~5秒训练 + ~60秒验证
- **总预计**: ~10-15分钟完成（10 epochs）

---

## 📈 训练完成后的评估

### 1. 评估 MNLI 准确率
```bash
# 评估任务1
python /data/xhl/Interpretable\ Feature-Space\ Regularization/mnli_dataset/gemma2eval/eval_gemma2_mnli_gen.py \
    --model_name_or_path /data/xhl/circuit-tracer/gemma2-ifsr-v1-full/best_model \
    --split validation_matched

# 评估任务2
python /data/xhl/Interpretable\ Feature-Space\ Regularization/mnli_dataset/gemma2eval/eval_gemma2_mnli_gen.py \
    --model_name_or_path /data/xhl/circuit-tracer/gemma2-ifsr-v1-200only/best_model \
    --split validation_matched
```

### 2. 重新做归因，检查错误边是否减少
```bash
# 对比训练前后的错误边
# TODO: 训练完成后运行
```

---

## 🎯 预期效果

### 任务1 (全量版本)
- **准确率**: 36.87% → **40-42%** (预期提升 3-5%)
- **错误边数**: 2105 → **1400-1600** (预期减少 25-35%)
- **泛化能力**: ✅ 好

### 任务2 (200条版本)
- **准确率**: 在这125条上应该能达到 **80-90%**
- **但**: 泛化到其他数据可能很差（过拟合风险）
- **用途**: 概念验证，不适合实际使用

---

## 📁 输出文件

### 任务1
```
/data/xhl/circuit-tracer/gemma2-ifsr-v1-full/
├── config.json                    # 训练配置
├── train.log                      # 训练日志
├── best_model/                    # 最佳模型
│   ├── config.json
│   ├── model-*.safetensors
│   └── tokenizer*
└── checkpoint-epoch-*/            # 各epoch checkpoint
```

### 任务2
```
/data/xhl/circuit-tracer/gemma2-ifsr-v1-200only/
├── config.json
├── train.log
├── best_model/
└── checkpoint-epoch-*/
```

---

## 🚀 下一步

1. **等待训练完成**（约10-15分钟）
2. **评估两个模型**的准确率
3. **对比分析**：哪个方案效果更好
4. **决定后续方向**：
   - 如果任务1效果好 → 用全量数据（392k）再训一版
   - 如果任务2效果好 → 需要更多带归因的数据
   - 或者尝试方案2（条件惩罚）

---

**两个训练任务都已启动，等待结果中...** 🎉
