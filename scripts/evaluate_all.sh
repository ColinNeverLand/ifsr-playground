#!/bin/bash
# 评测所有IFSR模型

VAL_DATA="/data/xhl/Interpretable Feature-Space Regularization/mnli_dataset/validation_matched.jsonl"

echo "=========================================="
echo "开始评测所有IFSR训练的模型"
echo "=========================================="
echo ""

# 评测任务1: IFSR v1.0 Full (λ=0.1, 5000样本)
echo "📊 [1/3] 评测 IFSR-v1-Full (λ=0.1, 5000样本)..."
echo "模型路径: /data/xhl/circuit-tracer/gemma2-ifsr-v1-full/best_model"
echo ""

CUDA_VISIBLE_DEVICES=0 python /data/xhl/Interpretable\ Feature-Space\ Regularization/mnli_dataset/gemma2eval/eval_gemma2_mnli_gen.py \
    --model_name_or_path /data/xhl/circuit-tracer/gemma2-ifsr-v1-full/best_model \
    --split matched \
    --batch_size 8 \
    > /data/xhl/circuit-tracer/eval_results/ifsr_v1_full.log 2>&1

echo "✅ 完成！结果保存到: /data/xhl/circuit-tracer/eval_results/ifsr_v1_full.log"
echo ""

# 评测任务2: IFSR v1.0 200-only (λ=0.1, 125错误样本)
echo "📊 [2/3] 评测 IFSR-v1-200only (λ=0.1, 125错误样本)..."
echo "模型路径: /data/xhl/circuit-tracer/gemma2-ifsr-v1-200only/best_model"
echo ""

CUDA_VISIBLE_DEVICES=0 python /data/xhl/Interpretable\ Feature-Space\ Regularization/mnli_dataset/gemma2eval/eval_gemma2_mnli_gen.py \
    --model_name_or_path /data/xhl/circuit-tracer/gemma2-ifsr-v1-200only/best_model \
    --split matched \
    --batch_size 8 \
    > /data/xhl/circuit-tracer/eval_results/ifsr_v1_200only.log 2>&1

echo "✅ 完成！结果保存到: /data/xhl/circuit-tracer/eval_results/ifsr_v1_200only.log"
echo ""

# 评测对照组: Control (λ=0.0, 5000样本, 普通SFT)
echo "📊 [3/3] 评测 Control-lambda0 (λ=0.0, 5000样本, 普通SFT)..."
echo "模型路径: /data/xhl/circuit-tracer/gemma2-ifsr-v1-control-lambda0/best_model"
echo ""

CUDA_VISIBLE_DEVICES=0 python /data/xhl/Interpretable\ Feature-Space\ Regularization/mnli_dataset/gemma2eval/eval_gemma2_mnli_gen.py \
    --model_name_or_path /data/xhl/circuit-tracer/gemma2-ifsr-v1-control-lambda0/best_model \
    --split matched \
    --batch_size 8 \
    > /data/xhl/circuit-tracer/eval_results/control_lambda0.log 2>&1

echo "✅ 完成！结果保存到: /data/xhl/circuit-tracer/eval_results/control_lambda0.log"
echo ""

echo "=========================================="
echo "🎉 所有评测完成！"
echo "=========================================="
echo ""
echo "📊 汇总结果:"
echo ""

# 提取准确率
for model in ifsr_v1_full ifsr_v1_200only control_lambda0; do
    log_file="/data/xhl/circuit-tracer/eval_results/${model}.log"
    if [ -f "$log_file" ]; then
        acc=$(grep "Accuracy:" "$log_file" | tail -1)
        echo "[$model] $acc"
    fi
done

echo ""
echo "详细结果请查看:"
echo "  - /data/xhl/circuit-tracer/eval_results/ifsr_v1_full.log"
echo "  - /data/xhl/circuit-tracer/eval_results/ifsr_v1_200only.log"
echo "  - /data/xhl/circuit-tracer/eval_results/control_lambda0.log"
