#!/bin/bash
# 修复设备索引问题的归因测试

# 方法1：不设置CUDA_VISIBLE_DEVICES，直接指定物理GPU
unset CUDA_VISIBLE_DEVICES

PYTHON="/data/xhl/miniconda3/envs/ifsr_test/bin/python"
TEST_DIR="/data/xhl/IFSR-project/test_fixed"

mkdir -p "$TEST_DIR"

echo "======================================"
echo "修复后的归因测试"
echo "======================================"
echo ""
echo "使用物理GPU 7，device参数设为 cuda:7"
echo ""

cd /data/xhl/circuit-tracer

$PYTHON batch_mnli_attribution.py \
    --model_type sft \
    --dataset validation_matched \
    --max_samples 5 \
    --output_dir "$TEST_DIR/attribution" \
    --device cuda:7 \
    2>&1 | tee "$TEST_DIR/attribution.log"

echo ""
echo "检查输出..."
ls -lh "$TEST_DIR/attribution/sft_validation_matched/"

if [ -f "$TEST_DIR/attribution/sft_validation_matched/attribution_graphs.pt" ]; then
    echo ""
    echo "✅ 归因成功！"
    $PYTHON -c "
import torch
graphs = torch.load('$TEST_DIR/attribution/sft_validation_matched/attribution_graphs.pt')
print(f'归因图数量: {len(graphs)}')
"
else
    echo ""
    echo "❌ 归因失败"
fi
