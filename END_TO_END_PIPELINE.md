# IFSR端到端完整流程

从零开始到90%准确率的完整指南

## 🎯 流程概览

```
数据准备 → CLT训练 → 格式转换 → 归因分析 → 错误边识别 → IFSR训练 → 评测
   ↓          ↓          ↓           ↓            ↓             ↓        ↓
  10分钟    8-10小时    5分钟      30分钟        5分钟       10小时     10分钟
```

**总耗时**: 约20小时（主要是训练时间）

---

## 步骤0: 环境准备

### 安装依赖

```bash
cd /path/to/IFSR-project

# 创建环境
conda create -n ifsr python=3.10
conda activate ifsr

# 安装核心依赖
pip install -r requirements.txt

# 安装circuit-tracer（本地）
cd circuit-tracer
pip install -e .
cd TransformerLens
pip install -e .
cd ../..

# 安装IFSR
pip install -e .

# 安装CLT训练依赖
cd clt-training
pip install -e .
cd ..
```

### 准备数据

```bash
# 下载MNLI数据集（如果还没有）
# 期望格式：data/mnli/train.jsonl, validation_matched.jsonl
```

---

## 步骤1: 准备CLT训练数据 (10分钟)

```bash
python clt-training/data_prep/prepare_mnli.py \
    --input_dir ./data/mnli \
    --output_dir ./data/mnli_clt_dataset

# 输出: ./data/mnli_clt_dataset/dataset/
```

**验证**:
```bash
ls ./data/mnli_clt_dataset/dataset/
# 应该看到: dataset_info.json, state.json, data/
```

---

## 步骤2: 训练CLT (8-10小时) ⏰

### 方法A: 使用提供的脚本（推荐）

```bash
# 编辑脚本中的GPU配置
vim clt-training/scripts/train_clt_mnli.sh
# 修改 CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 为你可用的GPU

# 运行训练
bash clt-training/scripts/train_clt_mnli.sh
```

### 方法B: 自定义训练

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

python -m clt-training.sparsify \
    --model google/gemma-2-2b \
    --dataset ./data/mnli_clt_dataset/dataset \
    --layers 18..25 \
    --num-latents 16384 \
    --n-targets 26 \
    --k 16 \
    --expansion-factor 64 \
    --optimizer adam8 \
    --batch-size 1 \
    --learning-rate 3e-4 \
    --max-steps 100000 \
    --output-dir ./outputs/clt_mnli \
    2>&1 | tee ./outputs/clt_mnli/training.log
```

**训练监控**:
```bash
# 实时查看日志
tail -f ./outputs/clt_mnli/training.log

# 查看GPU使用
watch -n 1 nvidia-smi
```

**预期输出**:
```
outputs/clt_mnli/
├── W_enc_0.safetensors
├── W_dec_0.safetensors
├── W_enc_1.safetensors
├── W_dec_1.safetensors
├── ...
├── W_enc_7.safetensors
├── W_dec_7.safetensors
├── config.json
└── training.log
```

**验证**:
```bash
ls ./outputs/clt_mnli/*.safetensors | wc -l
# 应该是16 (8层 × 2文件/层)
```

---

## 步骤3: CLT格式转换 (5分钟)

```bash
python src/clt/convert_clt.py \
    --src ./outputs/clt_mnli \
    --dst ./outputs/clt_converted \
    --model-name gemma-2-2b \
    --hidden-size 2304 \
    --k 16
```

**验证**:
```bash
ls ./outputs/clt_converted/
# 应该看到: model.layers.0/, model.layers.1/, ..., config.json
```

---

## 步骤4: 归因分析 (30分钟)

```bash
python src/attribution/batch_mnli_attribution.py \
    --model_path /path/to/base-or-sft-model \
    --clt_path ./outputs/clt_converted \
    --data_path ./data/mnli/validation_matched.jsonl \
    --output_dir ./outputs/attribution \
    --max_samples 200 \
    --model_type base  # 或 sft

# GPU使用: 1个GPU
export CUDA_VISIBLE_DEVICES=0
```

**预期输出**:
```
outputs/attribution/
├── attribution_graphs.pt    # 归因图
├── results.json             # 统计结果
├── stats.json               # 特征统计
└── batch_200.log            # 日志
```

**验证准确率**:
```bash
grep "accuracy" ./outputs/attribution/results.json
# Base模型约30%, SFT模型约75-80%
```

---

## 步骤5: 识别错误边 (5分钟)

```bash
python src/attribution/analyze_error_edges.py \
    --attribution_dir ./outputs/attribution \
    --output_path ./outputs/error_edges.pt \
    --error_threshold 0.2 \
    --correct_threshold 0.15 \
    --min_count 5
```

**预期输出**:
```
找到 2105 个错误边
保存到: ./outputs/error_edges.pt
```

**验证**:
```bash
python -c "import torch; d=torch.load('./outputs/error_edges.pt'); print(f'错误边数量: {len(d[\"error_edges\"])}')"
```

---

## 步骤6: IFSR训练 (10小时) ⏰

### 快速测试 (5k样本, 30分钟)

```bash
# 准备小数据集
head -5000 ./data/mnli/train.jsonl > /tmp/train_5k.jsonl

# 快速训练
export CUDA_VISIBLE_DEVICES=0,1

python src/training/train_ifsr.py \
    --model_path /path/to/base-model \
    --clt_path ./outputs/clt_converted \
    --error_edges_path ./outputs/error_edges.pt \
    --train_data /tmp/train_5k.jsonl \
    --val_data ./data/mnli/validation_matched.jsonl \
    --output_dir ./outputs/ifsr_quick_test \
    --penalty_weight 0.15 \
    --batch_size 4 \
    --gradient_accumulation_steps 2 \
    --num_epochs 2 \
    --learning_rate 2e-5
```

**预期结果**: ~81% 准确率

### 全量训练 (373k样本, 10小时)

```bash
# 准备全量数据
python src/training/data_utils.py \
    --input ./data/mnli/train.jsonl \
    --train_output /tmp/mnli_train.jsonl \
    --val_output /tmp/mnli_val.jsonl \
    --train_ratio 0.95

# 全量训练
export CUDA_VISIBLE_DEVICES=0,1

python src/training/train_ifsr.py \
    --model_path /path/to/base-model \
    --clt_path ./outputs/clt_converted \
    --error_edges_path ./outputs/error_edges.pt \
    --train_data /tmp/mnli_train.jsonl \
    --val_data /tmp/mnli_val.jsonl \
    --output_dir ./outputs/ifsr_full \
    --penalty_weight 0.15 \
    --batch_size 4 \
    --gradient_accumulation_steps 2 \
    --num_epochs 3 \
    --learning_rate 2e-5 \
    2>&1 | tee ./outputs/ifsr_full/train.log
```

**预期结果**: ~90% 准确率

**训练监控**:
```bash
# 实时查看
tail -f ./outputs/ifsr_full/train.log

# 查看最新指标
grep "Train - Loss\|Val - Loss" ./outputs/ifsr_full/train.log | tail -10
```

---

## 步骤7: 评测 (10分钟)

```bash
python src/evaluation/eval_mnli.py \
    --model_path ./outputs/ifsr_full/best_model \
    --split matched \
    --batch_size 8
```

**预期输出**:
```
Model      : ./outputs/ifsr_full/best_model
Split      : matched
Total      : 9815
Correct    : 8876
Accuracy   : 0.9043
```

**对比评测** (可选):
```bash
# 评测Base模型
python src/evaluation/eval_mnli.py \
    --model_path /path/to/base-model \
    --split matched

# 评测SFT模型
python src/evaluation/eval_mnli.py \
    --model_path /path/to/sft-model \
    --split matched

# 对比结果
# Base: ~30%
# SFT: ~76%
# IFSR: ~90% 🎉
```

---

## 🔄 完整流程一键脚本

创建 `run_full_pipeline.sh`:

```bash
#!/bin/bash
set -e

echo "=========================================="
echo "IFSR完整流程"
echo "=========================================="

# 步骤1: 准备数据
echo "\n[1/7] 准备CLT训练数据..."
python clt-training/data_prep/prepare_mnli.py \
    --input_dir ./data/mnli \
    --output_dir ./data/mnli_clt_dataset

# 步骤2: 训练CLT
echo "\n[2/7] 训练CLT (约8-10小时)..."
bash clt-training/scripts/train_clt_mnli.sh

# 步骤3: 格式转换
echo "\n[3/7] 转换CLT格式..."
python src/clt/convert_clt.py \
    --src ./outputs/clt_mnli \
    --dst ./outputs/clt_converted \
    --model-name gemma-2-2b

# 步骤4: 归因分析
echo "\n[4/7] 运行归因分析..."
python src/attribution/batch_mnli_attribution.py \
    --model_path /path/to/base-model \
    --clt_path ./outputs/clt_converted \
    --output_dir ./outputs/attribution \
    --max_samples 200

# 步骤5: 识别错误边
echo "\n[5/7] 识别错误边..."
python src/attribution/analyze_error_edges.py \
    --attribution_dir ./outputs/attribution \
    --output_path ./outputs/error_edges.pt

# 步骤6: IFSR训练
echo "\n[6/7] IFSR训练 (约10小时)..."
python src/training/train_ifsr.py \
    --model_path /path/to/base-model \
    --clt_path ./outputs/clt_converted \
    --error_edges_path ./outputs/error_edges.pt \
    --train_data ./data/mnli/train.jsonl \
    --val_data ./data/mnli/validation_matched.jsonl \
    --output_dir ./outputs/ifsr_full \
    --penalty_weight 0.15 \
    --num_epochs 3

# 步骤7: 评测
echo "\n[7/7] 评测模型..."
python src/evaluation/eval_mnli.py \
    --model_path ./outputs/ifsr_full/best_model \
    --split matched

echo "\n=========================================="
echo "✅ 完整流程结束！"
echo "=========================================="
```

---

## 📊 性能基准

在我们的环境(A100 80GB × 6)上的实际耗时：

| 步骤 | 耗时 | GPU占用 |
|------|------|---------|
| 1. 数据准备 | 10分钟 | - |
| 2. CLT训练 | 10小时 | 45GB × 6 |
| 3. 格式转换 | 5分钟 | - |
| 4. 归因分析 | 30分钟 | 35GB × 1 |
| 5. 错误边识别 | 5分钟 | - |
| 6. IFSR训练 | 10小时 | 37GB × 2 |
| 7. 评测 | 10分钟 | 28GB × 1 |
| **总计** | **~20小时** | - |

---

## 🛠️ 常见问题

### Q1: CLT训练OOM怎么办？

**答**: 减少资源占用：
```bash
--batch-size 1 \
--gradient-accumulation-steps 8 \
--expansion-factor 32 \
--layers 21..25  # 只训练4层
```

### Q2: 可以跳过CLT训练吗？

**答**: 可以，如果你已有预训练的CLT：
1. 下载预训练CLT
2. 直接从步骤3开始

### Q3: 训练中断了怎么办？

**答**: 
- CLT训练：从最新checkpoint恢复
- IFSR训练：脚本会自动保存checkpoint

### Q4: 如何调整λ值？

**答**: 尝试不同的penalty_weight：
- λ=0.1: 保守 (81%准确率)
- λ=0.15: 推荐 (90%准确率)
- λ=0.2: 激进 (待测试)

---

## ✅ 检查清单

训练前确认：
- [ ] 环境安装完整
- [ ] 数据已准备好
- [ ] GPU资源充足
- [ ] 磁盘空间充足 (至少100GB)

训练后验证：
- [ ] CLT文件完整 (16个.safetensors)
- [ ] 转换后目录正确 (8个model.layers.i/)
- [ ] 错误边数量合理 (~2000个)
- [ ] 训练日志正常
- [ ] 最终准确率符合预期

---

## 🎯 预期结果

| 模型 | 准确率 | 提升 |
|------|--------|------|
| Base | ~30% | - |
| SFT | ~76% | - |
| IFSR v1 (5k) | ~81% | +5% |
| **IFSR v2 (373k)** | **~90%** | **+14%** |

---

**开始你的IFSR之旅吧！** 🚀
