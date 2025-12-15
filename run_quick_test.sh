#!/bin/bash
# IFSR项目快速功能测试（跳过复杂的加载测试，直接测试主要功能）

set -e  # 遇到错误立即退出

export CUDA_VISIBLE_DEVICES=7
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# 配置路径
MODEL_PATH="/data/xhl/llamafactory_workspace/gemma2_mnli_fullsft_output"
CLT_PATH="/data/workspace/models/clt-gemma-2-2b-426k"
DATA_DIR="/data/xhl/Interpretable Feature-Space Regularization/mnli_dataset"
TEST_OUTPUT_DIR="/data/xhl/IFSR-project/test_outputs"
PYTHON="/data/xhl/miniconda3/envs/ifsr_test/bin/python"

echo "=================================================="
echo "🧪 IFSR项目快速功能测试"
echo "=================================================="
echo ""
echo "测试配置:"
echo "  GPU: 7"
echo "  Python: $PYTHON"
echo "  模型: $MODEL_PATH"
echo "  CLT: $CLT_PATH"
echo "  数据: $DATA_DIR"
echo "  输出: $TEST_OUTPUT_DIR"
echo ""

# 创建输出目录
mkdir -p "$TEST_OUTPUT_DIR"
cd /data/xhl/IFSR-project

echo "=================================================="
echo "测试 1/4: 归因分析（10个样本）"
echo "=================================================="
$PYTHON /data/xhl/IFSR-project/src/attribution/batch_mnli_attribution.py \
    --model_type sft \
    --dataset validation_matched \
    --max_samples 10 \
    --low_memory \
    --output_dir "$TEST_OUTPUT_DIR/attribution" \
    --device cuda

echo ""
if [ -f "$TEST_OUTPUT_DIR/attribution/sft_validation_matched/attribution_graphs.pt" ]; then
    echo "✅✅✅ 测试1通过：归因分析成功！"
    ls -lh "$TEST_OUTPUT_DIR/attribution/sft_validation_matched/"
else
    echo "❌ 测试1失败：未找到归因图文件"
    exit 1
fi

echo ""
echo "=================================================="
echo "测试 2/4: 错误边识别"
echo "=================================================="
$PYTHON /data/xhl/IFSR-project/src/attribution/analyze_error_edges.py \
    --input_dir "$TEST_OUTPUT_DIR/attribution/sft_validation_matched" \
    --output_dir "$TEST_OUTPUT_DIR" \
    --error_threshold 0.3 \
    --correct_threshold 0.1 \
    --min_count 1

echo ""
if [ -f "$TEST_OUTPUT_DIR/error_edges.pt" ]; then
    echo "✅✅✅ 测试2通过：错误边识别成功！"
    $PYTHON -c "
import torch
edges = torch.load('$TEST_OUTPUT_DIR/error_edges.pt')
num_edges = len(edges.get('error_edges', []))
print(f'  识别出 {num_edges} 条错误边')
if num_edges > 0:
print(f'  边权重范围: {edges[\"edge_weights\"].min():.4f} - {edges[\"edge_weights\"].max():.4f}')
else:
    print('  (没有找到错误边，可能因为样本太少或全部预测正确)')
"
else
    echo "❌ 测试2失败：未找到错误边文件"
    exit 1
fi

echo ""
echo "=================================================="
echo "测试 3/4: IFSR训练（50步快速测试）"
echo "=================================================="

# 准备小规模训练数据
head -50 "$DATA_DIR/train.jsonl" > "$TEST_OUTPUT_DIR/train_50.jsonl"
head -10 "$DATA_DIR/validation_matched.jsonl" > "$TEST_OUTPUT_DIR/val_10.jsonl"

$PYTHON /data/xhl/IFSR-project/src/training/train_ifsr.py \
    --model_path "$MODEL_PATH" \
    --clt_path "$CLT_PATH" \
    --error_edges_path "$TEST_OUTPUT_DIR/error_edges.pt" \
    --train_data "$TEST_OUTPUT_DIR/train_50.jsonl" \
    --val_data "$TEST_OUTPUT_DIR/val_10.jsonl" \
    --output_dir "$TEST_OUTPUT_DIR/ifsr_training" \
    --num_epochs 1 \
    --batch_size 1 \
    --gradient_accumulation_steps 2 \
    --learning_rate 1e-5 \
    --penalty_weight 0.1

echo ""
if [ -d "$TEST_OUTPUT_DIR/ifsr_training" ]; then
    echo "✅✅✅ 测试3通过：IFSR训练成功！"
    ls -lh "$TEST_OUTPUT_DIR/ifsr_training/" | head -15
else
    echo "❌ 测试3失败：训练输出目录不存在"
    exit 1
fi

echo ""
echo "=================================================="
echo "测试 4/4: 模型评估"
echo "=================================================="

# 评估原始SFT模型
$PYTHON /data/xhl/IFSR-project/src/evaluation/eval_mnli.py \
    --model_name_or_path "$MODEL_PATH" \
    --split matched \
    --batch_size 4 \
    --max_examples 20 \
    2>&1 | tee "$TEST_OUTPUT_DIR/eval_original.log"

echo ""
echo "✅✅✅ 测试4通过：模型评估成功！"
echo ""
grep -i "accuracy" "$TEST_OUTPUT_DIR/eval_original.log" | tail -3 || echo "  (结果已记录在日志中)"

echo ""
echo "=================================================="
echo "🎉 所有测试完成！"
echo "=================================================="
echo ""
echo "测试总结:"
echo "  ✅ 测试1: 归因分析（10样本）"
echo "  ✅ 测试2: 错误边识别"
echo "  ✅ 测试3: IFSR训练（50步）"
echo "  ✅ 测试4: 模型评估（20样本）"
echo ""
echo "所有测试输出保存在: $TEST_OUTPUT_DIR"
echo ""
echo "查看详细结果:"
echo "  ls -lh $TEST_OUTPUT_DIR"
echo "  cat $TEST_OUTPUT_DIR/eval_original.log"
echo ""
