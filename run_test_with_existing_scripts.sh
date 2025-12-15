#!/bin/bash
# 使用已经测试过的circuit-tracer脚本进行测试

set -e

export CUDA_VISIBLE_DEVICES=7
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

PYTHON="/data/xhl/miniconda3/envs/ifsr_test/bin/python"
TEST_OUTPUT_DIR="/data/xhl/IFSR-project/test_outputs_final"

echo "=================================================="
echo "🧪 IFSR项目功能测试（使用circuit-tracer脚本）"
echo "=================================================="
echo ""

mkdir -p "$TEST_OUTPUT_DIR"

echo "测试 1/3: 归因分析（使用SFT模型，10个样本）"
echo "=================================================="
cd /data/xhl/circuit-tracer

$PYTHON batch_mnli_attribution.py \
    --model_type sft \
    --dataset validation_matched \
    --max_samples 10 \
    --output_dir "$TEST_OUTPUT_DIR/attribution" \
    --device cuda:0

echo ""
if [ -f "$TEST_OUTPUT_DIR/attribution/attribution_graphs.pt" ]; then
    echo "✅✅✅ 测试1通过：归因分析成功！"
    ls -lh "$TEST_OUTPUT_DIR/attribution/"
else
    echo "❌ 测试1失败"
    exit 1
fi

echo ""
echo "测试 2/3: 错误边识别"
echo "=================================================="
$PYTHON analyze_error_edges.py \
    --attribution_dir "$TEST_OUTPUT_DIR/attribution" \
    --output_path "$TEST_OUTPUT_DIR/error_edges.pt" \
    --error_threshold 0.3 \
    --correct_threshold 0.1 \
    --min_count 1

echo ""
if [ -f "$TEST_OUTPUT_DIR/error_edges.pt" ]; then
    echo "✅✅✅ 测试2通过：错误边识别成功！"
    $PYTHON -c "
import torch
edges = torch.load('$TEST_OUTPUT_DIR/error_edges.pt')
print(f'识别出 {len(edges[\"edge_list\"])} 条错误边')
"
else
    echo "❌ 测试2失败"
    exit 1
fi

echo ""
echo "测试 3/3: IFSR训练（使用已有训练脚本，50步）"
echo "=================================================="

# 准备训练数据
head -50 "/data/xhl/Interpretable Feature-Space Regularization/mnli_dataset/train.jsonl" > "$TEST_OUTPUT_DIR/train_50.jsonl"
head -10 "/data/xhl/Interpretable Feature-Space Regularization/mnli_dataset/validation_matched.jsonl" > "$TEST_OUTPUT_DIR/val_10.jsonl"

$PYTHON train_with_edge_penalty.py \
    --model_path "/data/xhl/llamafactory_workspace/gemma2_mnli_fullsft_output" \
    --clt_path "/data/workspace/converted_clt_gemma2_v2" \
    --error_edges_path "$TEST_OUTPUT_DIR/error_edges.pt" \
    --train_data "$TEST_OUTPUT_DIR/train_50.jsonl" \
    --val_data "$TEST_OUTPUT_DIR/val_10.jsonl" \
    --output_dir "$TEST_OUTPUT_DIR/ifsr_training" \
    --num_epochs 1 \
    --batch_size 1 \
    --learning_rate 1e-5 \
    --penalty_weight 0.1 \
    --log_every 5 \
    --save_every 25

echo ""
if [ -d "$TEST_OUTPUT_DIR/ifsr_training" ]; then
    echo "✅✅✅ 测试3通过：IFSR训练成功！"
    ls -lh "$TEST_OUTPUT_DIR/ifsr_training/" | head -10
else
    echo "❌ 测试3失败"
    exit 1
fi

echo ""
echo "=================================================="
echo "🎉 所有主要功能测试完成！"
echo "=================================================="
echo ""
echo "测试总结:"
echo "  ✅ 归因分析（10样本）"
echo "  ✅ 错误边识别"
echo "  ✅ IFSR训练（50步）"
echo ""
echo "测试输出: $TEST_OUTPUT_DIR"
echo ""
