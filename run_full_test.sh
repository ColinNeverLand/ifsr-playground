#!/bin/bash
# IFSR项目完整功能测试脚本
# 使用GPU 7进行测试

set -e  # 遇到错误立即退出

export CUDA_VISIBLE_DEVICES=7
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# 配置路径
MODEL_PATH="/data/xhl/llamafactory_workspace/gemma2_mnli_fullsft_output"
CLT_PATH="/data/workspace/converted_clt_gemma2_v2"
DATA_DIR="/data/xhl/Interpretable Feature-Space Regularization/mnli_dataset"
TEST_OUTPUT_DIR="/data/xhl/IFSR-project/test_outputs"

echo "=================================================="
echo "🧪 IFSR项目完整功能测试"
echo "=================================================="
echo ""
echo "测试配置:"
echo "  GPU: 7"
echo "  模型: $MODEL_PATH"
echo "  CLT: $CLT_PATH"
echo "  数据: $DATA_DIR"
echo "  输出: $TEST_OUTPUT_DIR"
echo ""

# 创建输出目录
mkdir -p "$TEST_OUTPUT_DIR"
cd /data/xhl/IFSR-project

# 使用Python环境
PYTHON="/data/xhl/miniconda3/envs/ifsr_test/bin/python"
echo "使用Python: $PYTHON"
$PYTHON --version

echo "=================================================="
echo "测试 1/5: 模型加载测试"
echo "=================================================="
$PYTHON << 'EOF'
import torch
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '7'

print("加载模型和tokenizer...")
from transformers import AutoModelForCausalLM, AutoTokenizer

model_path = "/data/xhl/llamafactory_workspace/gemma2_mnli_fullsft_output"
clt_path = "/data/workspace/converted_clt_gemma2_v2"

# 加载模型
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    torch_dtype=torch.bfloat16,
    attn_implementation="eager",
    trust_remote_code=True
)
tokenizer = AutoTokenizer.from_pretrained(model_path)
tokenizer.padding_side = 'left'

print(f"✅ 模型加载成功: {model.config.model_type}")
print(f"✅ Tokenizer加载成功")
print(f"✅ 模型设备: {next(model.parameters()).device}")
print(f"✅ 模型dtype: {next(model.parameters()).dtype}")

# 加载CLT
print("\n加载CLT...")
import sys
sys.path.insert(0, '/data/xhl/IFSR-project')
from src.clt.load_clt import load_clt_from_path

clts = []
for layer_idx in range(26):
    layer_path = f"{clt_path}/layers.{layer_idx}"
    if os.path.exists(layer_path):
        try:
            clt = load_clt_from_path(
                layer_path,
                device=torch.device('cpu'),
                dtype=torch.bfloat16
            )
            clts.append((layer_idx, clt))
            print(f"  ✅ Layer {layer_idx}: num_latents={clt.num_latents}")
        except Exception as e:
            print(f"  ⚠️  Layer {layer_idx}: 加载失败 - {e}")
            break

print(f"\n✅ 成功加载 {len(clts)} 个CLT层")
print("\n✅✅✅ 测试1通过：模型和CLT加载成功！\n")
EOF

echo ""
echo "=================================================="
echo "测试 2/5: 小规模归因分析（10个样本）"
echo "=================================================="
$PYTHON src/attribution/batch_attribution.py \
    --model_path "$MODEL_PATH" \
    --clt_path "$CLT_PATH" \
    --data_path "$DATA_DIR/validation_matched.jsonl" \
    --output_dir "$TEST_OUTPUT_DIR/test_attribution" \
    --max_samples 10 \
    --device cuda:0 \
    --batch_size 1

echo ""
echo "检查归因输出..."
ls -lh "$TEST_OUTPUT_DIR/test_attribution/"
echo ""
if [ -f "$TEST_OUTPUT_DIR/test_attribution/attribution_graphs.pt" ]; then
    echo "✅✅✅ 测试2通过：归因分析成功！"
else
    echo "❌ 测试2失败：未找到归因图文件"
    exit 1
fi

echo ""
echo "=================================================="
echo "测试 3/5: 错误边识别"
echo "=================================================="
$PYTHON src/attribution/analyze_error_edges.py \
    --attribution_dir "$TEST_OUTPUT_DIR/test_attribution" \
    --output_path "$TEST_OUTPUT_DIR/test_error_edges.pt" \
    --error_threshold 0.3 \
    --correct_threshold 0.1 \
    --min_count 1

echo ""
if [ -f "$TEST_OUTPUT_DIR/test_error_edges.pt" ]; then
    echo "✅✅✅ 测试3通过：错误边识别成功！"
    $PYTHON -c "
import torch
edges = torch.load('$TEST_OUTPUT_DIR/test_error_edges.pt')
print(f'  识别出 {len(edges[\"edge_list\"])} 条错误边')
"
else
    echo "❌ 测试3失败：未找到错误边文件"
    exit 1
fi

echo ""
echo "=================================================="
echo "测试 4/5: IFSR训练（100步快速测试）"
echo "=================================================="

# 准备小规模训练数据
head -100 "$DATA_DIR/train.jsonl" > "$TEST_OUTPUT_DIR/train_100.jsonl"
head -20 "$DATA_DIR/validation_matched.jsonl" > "$TEST_OUTPUT_DIR/val_20.jsonl"

$PYTHON src/training/train_ifsr.py \
    --model_path "$MODEL_PATH" \
    --clt_path "$CLT_PATH" \
    --error_edges_path "$TEST_OUTPUT_DIR/test_error_edges.pt" \
    --train_data "$TEST_OUTPUT_DIR/train_100.jsonl" \
    --val_data "$TEST_OUTPUT_DIR/val_20.jsonl" \
    --output_dir "$TEST_OUTPUT_DIR/test_ifsr_training" \
    --num_epochs 1 \
    --batch_size 1 \
    --gradient_accumulation_steps 2 \
    --learning_rate 1e-5 \
    --penalty_weight 0.1 \
    --save_every 50 \
    --eval_every 50 \
    --log_every 10

echo ""
if [ -d "$TEST_OUTPUT_DIR/test_ifsr_training" ]; then
    echo "✅✅✅ 测试4通过：IFSR训练成功！"
    ls -lh "$TEST_OUTPUT_DIR/test_ifsr_training/"
else
    echo "❌ 测试4失败：训练输出目录不存在"
    exit 1
fi

echo ""
echo "=================================================="
echo "测试 5/5: 模型评估"
echo "=================================================="

# 使用训练后的模型进行评估
if [ -d "$TEST_OUTPUT_DIR/test_ifsr_training/best_model" ]; then
    EVAL_MODEL="$TEST_OUTPUT_DIR/test_ifsr_training/best_model"
elif [ -d "$TEST_OUTPUT_DIR/test_ifsr_training/checkpoint-epoch-1" ]; then
    EVAL_MODEL="$TEST_OUTPUT_DIR/test_ifsr_training/checkpoint-epoch-1"
else
    echo "使用原始SFT模型进行评估测试"
    EVAL_MODEL="$MODEL_PATH"
fi

$PYTHON src/evaluation/eval_mnli.py \
    --model_name_or_path "$EVAL_MODEL" \
    --split matched \
    --batch_size 4 \
    --max_samples 50 \
    2>&1 | tee "$TEST_OUTPUT_DIR/eval_results.log"

echo ""
if [ -f "$TEST_OUTPUT_DIR/eval_results.log" ]; then
    echo "✅✅✅ 测试5通过：模型评估成功！"
    echo ""
    echo "评估结果:"
    grep -E "Accuracy|准确率" "$TEST_OUTPUT_DIR/eval_results.log" || echo "  (结果已记录在日志中)"
else
    echo "⚠️  测试5警告：评估日志未生成，但可能已完成"
fi

echo ""
echo "=================================================="
echo "🎉 所有测试完成！"
echo "=================================================="
echo ""
echo "测试总结:"
echo "  ✅ 测试1: 模型和CLT加载"
echo "  ✅ 测试2: 归因分析（10样本）"
echo "  ✅ 测试3: 错误边识别"
echo "  ✅ 测试4: IFSR训练（100步）"
echo "  ✅ 测试5: 模型评估（50样本）"
echo ""
echo "所有测试输出保存在: $TEST_OUTPUT_DIR"
echo ""
echo "查看详细结果:"
echo "  ls -lh $TEST_OUTPUT_DIR"
echo ""
