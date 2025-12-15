#!/bin/bash
# 使用CUDA_VISIBLE_DEVICES映射，避免设备索引问题

export CUDA_VISIBLE_DEVICES=7
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

PYTHON="/data/xhl/miniconda3/envs/ifsr_test/bin/python"
TEST_DIR="/data/xhl/IFSR-project/test_simple"

mkdir -p "$TEST_DIR"

echo "======================================"
echo "简化版归因测试"
echo "======================================"
echo ""
echo "CUDA_VISIBLE_DEVICES=7 (映射为cuda:0)"
echo "device参数=cuda (自动使用cuda:0)"
echo ""

cd /data/xhl/circuit-tracer

$PYTHON batch_mnli_attribution.py \
    --model_type sft \
    --dataset validation_matched \
    --max_samples 5 \
    --output_dir "$TEST_DIR/attribution" \
    --device cuda \
    2>&1 | tee "$TEST_DIR/attribution.log"

echo ""
if [ -f "$TEST_DIR/attribution/sft_validation_matched/attribution_graphs.pt" ]; then
    echo "✅✅✅ 归因成功！"
    ls -lh "$TEST_DIR/attribution/sft_validation_matched/"
    
    $PYTHON << 'EOF'
import torch
import json

# 加载结果
graphs = torch.load('/data/xhl/IFSR-project/test_simple/attribution/sft_validation_matched/attribution_graphs.pt')
with open('/data/xhl/IFSR-project/test_simple/attribution/sft_validation_matched/stats.json') as f:
    stats = json.load(f)

print(f"\n归因结果统计:")
print(f"  总样本数: {stats['total_samples']}")
print(f"  正确样本: {stats['correct_samples']}")
print(f"  错误样本: {stats['incorrect_samples']}")  
print(f"  准确率: {stats['accuracy']*100:.2f}%")
print(f"  归因图数量: {len(graphs)}")
EOF
else
    echo "❌ 归因失败，查看日志:"
    tail -50 "$TEST_DIR/attribution.log"
fi
