#!/bin/bash
# IFSR v2.0 - 全量数据训练
# 配置: λ=0.15, 3 epochs, 373k训练样本, 19.6k验证样本

MODEL_PATH="/data/workspace/models/gemma-2-2b"
CLT_PATH="/data/workspace/models/clt-gemma-2-2b-426k"
ERROR_EDGES_PATH="/data/xhl/circuit-tracer/mnli_attribution_results_200/base_validation_matched/error_analysis/error_edges.pt"
TRAIN_DATA="/tmp/mnli_full_train.jsonl"
VAL_DATA="/tmp/mnli_full_val.jsonl"
OUTPUT_DIR="/data/xhl/circuit-tracer/gemma2-ifsr-v2-full-lambda0.15"

# 使用GPU 0,1进行训练（多GPU加速）
export CUDA_VISIBLE_DEVICES=0,1

echo "=========================================="
echo "🚀 启动 IFSR v2.0 全量训练"
echo "=========================================="
echo ""
echo "配置信息:"
echo "  模型: gemma-2-2b"
echo "  CLT: clt-gemma-2-2b-426k"
echo "  训练样本: 373,066"
echo "  验证样本: 19,636"
echo "  λ (penalty_weight): 0.15"
echo "  Epochs: 3"
echo "  Batch size: 4"
echo "  Gradient accumulation: 2"
echo "  Effective batch size: 4 * 2 = 8"
echo "  Learning rate: 2e-5"
echo "  GPU: 0, 1"
echo ""
echo "输出目录: $OUTPUT_DIR"
echo ""
echo "预计训练时间: 约8-12小时（取决于GPU速度）"
echo "每个epoch约: 373066 / (4*2*2) = ~23,317 steps"
echo ""

nohup python train_with_edge_penalty.py \
    --model_path "$MODEL_PATH" \
    --clt_path "$CLT_PATH" \
    --error_edges_path "$ERROR_EDGES_PATH" \
    --train_data "$TRAIN_DATA" \
    --val_data "$VAL_DATA" \
    --output_dir "$OUTPUT_DIR" \
    --penalty_weight 0.15 \
    --batch_size 4 \
    --gradient_accumulation_steps 2 \
    --num_epochs 3 \
    --learning_rate 2e-5 \
    > "$OUTPUT_DIR/train.log" 2>&1 &

TRAIN_PID=$!

echo "✅ 训练已启动！"
echo "PID: $TRAIN_PID"
echo ""
echo "监控命令:"
echo "  查看日志: tail -f $OUTPUT_DIR/train.log"
echo "  查看进程: ps -p $TRAIN_PID"
echo "  查看GPU: nvidia-smi"
echo ""
echo "快速监控脚本:"
echo "  watch -n 5 'tail -20 $OUTPUT_DIR/train.log | grep -E \"Epoch|Loss|Step\"'"
