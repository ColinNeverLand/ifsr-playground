#!/usr/bin/env bash
set -euo pipefail

# 一键流程（面向 MNLI raw JSONL：premise/hypothesis/label）：
# 1) 从训练集划分 attribution 子集（用于找错误边） + train 子集（用于训练）
# 2) 用 (LLM + CLT) 在 attribution 子集上做归因，产出 attribution_graphs.pt
# 3) 统计错误边（analyze_error_edges.py）
# 4) 将语义化错误边转换为训练可用的 feature-index 边（F->F, ignore pos, drop logit/error/token）
# 5) 训练 baseline（penalty_weight=0）和 IFSR（penalty_weight>0）两套模型
# 6) 可选：在 MNLI 验证集上评估两套模型

PYTHON=${PYTHON:-"/data/xhl/miniconda3/envs/ifsr_test/bin/python"}
PROJECT_DIR=${PROJECT_DIR:-"/data/xhl/IFSR-project"}

MODEL_PATH=${MODEL_PATH:-"/data/workspace/models/gemma-2-2b"}
CLT_PATH=${CLT_PATH:-"/data/workspace/models/clt-gemma-2-2b-426k"}

# 训练数据：MNLI raw JSONL（含 premise/hypothesis/label）
TRAIN_JSONL=${TRAIN_JSONL:-"/data/xhl/Interpretable Feature-Space Regularization/mnli_dataset/train.jsonl"}
VAL_JSONL=${VAL_JSONL:-"/data/xhl/Interpretable Feature-Space Regularization/mnli_dataset/validation_matched.jsonl"}

# 划分策略
ATTR_SIZE=${ATTR_SIZE:-500}         # 归因子集大小
SPLIT_SEED=${SPLIT_SEED:-42}

# 归因配置
ATTR_MAX_FEATURE_NODES=${ATTR_MAX_FEATURE_NODES:-100}
ATTR_MAX_N_LOGITS=${ATTR_MAX_N_LOGITS:-5}
ATTR_DEVICE=${ATTR_DEVICE:-"cuda"}

# 错误边统计阈值（可调）
ERROR_THRESHOLD=${ERROR_THRESHOLD:-0.1}
CORRECT_THRESHOLD=${CORRECT_THRESHOLD:-0.05}
MIN_COUNT=${MIN_COUNT:-1}
LAYER_RANGE=${LAYER_RANGE:-""}      # 例如 "18-25"，为空则不限制

# 训练超参数（可调）
BASELINE_LR=${BASELINE_LR:-2e-5}
IFSR_LR=${IFSR_LR:-2e-5}
BATCH_SIZE=${BATCH_SIZE:-1}
GRAD_ACC=${GRAD_ACC:-4}
EPOCHS=${EPOCHS:-1}
PENALTY_WEIGHT=${PENALTY_WEIGHT:-0.1}

# 输出根目录
OUT_ROOT=${OUT_ROOT:-"$PROJECT_DIR/outputs/pipeline_base"}

# 评估（可选）
RUN_EVAL=${RUN_EVAL:-1}
EVAL_MAX_EXAMPLES=${EVAL_MAX_EXAMPLES:-200}
EVAL_BATCH_SIZE=${EVAL_BATCH_SIZE:-4}

mkdir -p "$OUT_ROOT"

ATTR_JSONL="$OUT_ROOT/attribution.jsonl"
TRAIN_REM_JSONL="$OUT_ROOT/train_remaining.jsonl"
DUMMY_EDGES_PT="$OUT_ROOT/empty_error_edges.pt"

ATTR_OUT_DIR="$OUT_ROOT/attribution"
EDGES_OUT_DIR="$OUT_ROOT/error_edges"
TRAIN_EDGES_PT="$OUT_ROOT/train_error_edges.pt"

BASELINE_OUT="$OUT_ROOT/baseline"
IFSR_OUT="$OUT_ROOT/ifsr"

echo "=================================================="
echo "IFSR pipeline"
echo "=================================================="
echo "MODEL_PATH   : $MODEL_PATH"
echo "CLT_PATH     : $CLT_PATH"
echo "TRAIN_JSONL  : $TRAIN_JSONL"
echo "VAL_JSONL    : $VAL_JSONL"
echo "ATTR_SIZE    : $ATTR_SIZE"
echo "OUT_ROOT     : $OUT_ROOT"
echo "--------------------------------------------------"

echo "[1/6] 划分 attribution/train 子集..."
$PYTHON - <<PY
import json, random
from pathlib import Path

src = Path("$TRAIN_JSONL")
out_attr = Path("$ATTR_JSONL")
out_train = Path("$TRAIN_REM_JSONL")

lines = src.read_text(encoding='utf-8').splitlines()
random.Random(int("$SPLIT_SEED")).shuffle(lines)
attr_n = min(int("$ATTR_SIZE"), len(lines))
attr = lines[:attr_n]
rest = lines[attr_n:]

out_attr.write_text("\n".join(attr) + "\n", encoding='utf-8')
out_train.write_text("\n".join(rest) + "\n", encoding='utf-8')
print(f"total={len(lines)} attr={len(attr)} train_remaining={len(rest)}")
PY

echo "[2/6] 归因（attribution 子集）..."
mkdir -p "$ATTR_OUT_DIR"
$PYTHON "$PROJECT_DIR/src/attribution/batch_mnli_attribution.py" \
  --model_path "$MODEL_PATH" \
  --model_tag base \
  --clt_path "$CLT_PATH" \
  --data_format mnli \
  --data_path "$ATTR_JSONL" \
  --max_samples "$ATTR_SIZE" \
  --max_feature_nodes "$ATTR_MAX_FEATURE_NODES" \
  --max_n_logits "$ATTR_MAX_N_LOGITS" \
  --output_dir "$ATTR_OUT_DIR" \
  --device "$ATTR_DEVICE"

echo "[3/6] 统计错误边（语义化）..."
mkdir -p "$EDGES_OUT_DIR"
LAYER_RANGE_ARG=""
if [ -n "$LAYER_RANGE" ]; then
  LAYER_RANGE_ARG="--layer_range $LAYER_RANGE"
fi

$PYTHON "$PROJECT_DIR/src/attribution/analyze_error_edges.py" \
  --input_dir "$ATTR_OUT_DIR/base_validation_matched" \
  --output_dir "$EDGES_OUT_DIR" \
  --error_threshold "$ERROR_THRESHOLD" \
  --correct_threshold "$CORRECT_THRESHOLD" \
  --min_count "$MIN_COUNT" \
  $LAYER_RANGE_ARG

echo "[4/6] 转换错误边为训练格式（F->F, drop E/T/L, ignore pos）..."
$PYTHON "$PROJECT_DIR/src/attribution/convert_semantic_edges_to_training_edges.py" \
  --input_pt "$EDGES_OUT_DIR/error_edges.pt" \
  --output_pt "$TRAIN_EDGES_PT" \
  --d_transcoder 16384 \
  --n_layers 26

echo "[5/6] 训练 baseline（penalty_weight=0）与 IFSR（penalty_weight>0）..."
# baseline 用空错误边文件（保持代码路径一致）
$PYTHON - <<PY
import torch
from pathlib import Path
p=Path("$DUMMY_EDGES_PT")
p.parent.mkdir(parents=True, exist_ok=True)
edge=torch.zeros((0,2), dtype=torch.long)
w=torch.zeros((0,), dtype=torch.float)
torch.save({"error_edges": edge, "edge_weights": w, "meta": {"empty": True}}, p)
print('saved', p)
PY

mkdir -p "$BASELINE_OUT" "$IFSR_OUT"

# baseline
$PYTHON "$PROJECT_DIR/src/training/train_ifsr.py" \
  --model_path "$MODEL_PATH" \
  --clt_path "$CLT_PATH" \
  --error_edges_path "$DUMMY_EDGES_PT" \
  --train_data "$TRAIN_REM_JSONL" \
  --val_data "$VAL_JSONL" \
  --output_dir "$BASELINE_OUT" \
  --num_epochs "$EPOCHS" \
  --batch_size "$BATCH_SIZE" \
  --learning_rate "$BASELINE_LR" \
  --gradient_accumulation_steps "$GRAD_ACC" \
  --penalty_weight 0.0

# ifsr
$PYTHON "$PROJECT_DIR/src/training/train_ifsr.py" \
  --model_path "$MODEL_PATH" \
  --clt_path "$CLT_PATH" \
  --error_edges_path "$TRAIN_EDGES_PT" \
  --train_data "$TRAIN_REM_JSONL" \
  --val_data "$VAL_JSONL" \
  --output_dir "$IFSR_OUT" \
  --num_epochs "$EPOCHS" \
  --batch_size "$BATCH_SIZE" \
  --learning_rate "$IFSR_LR" \
  --gradient_accumulation_steps "$GRAD_ACC" \
  --penalty_weight "$PENALTY_WEIGHT"

echo "[6/6] 评估（可选）..."
if [ "$RUN_EVAL" -eq 1 ]; then
  # 优先评估 best_model；如果没有则评估 checkpoint-epoch-1
  BASE_MODEL_EVAL="$BASELINE_OUT/best_model"
  if [ ! -d "$BASE_MODEL_EVAL" ]; then
    BASE_MODEL_EVAL="$BASELINE_OUT/checkpoint-epoch-1"
  fi

  IFSR_MODEL_EVAL="$IFSR_OUT/best_model"
  if [ ! -d "$IFSR_MODEL_EVAL" ]; then
    IFSR_MODEL_EVAL="$IFSR_OUT/checkpoint-epoch-1"
  fi

  echo "Eval baseline: $BASE_MODEL_EVAL"
  $PYTHON "$PROJECT_DIR/src/evaluation/eval_mnli.py" \
    --model_name_or_path "$BASE_MODEL_EVAL" \
    --split matched \
    --max_examples "$EVAL_MAX_EXAMPLES" \
    --batch_size "$EVAL_BATCH_SIZE" \
    2>&1 | tee "$OUT_ROOT/eval_baseline.log"

  echo "Eval ifsr: $IFSR_MODEL_EVAL"
  $PYTHON "$PROJECT_DIR/src/evaluation/eval_mnli.py" \
    --model_name_or_path "$IFSR_MODEL_EVAL" \
    --split matched \
    --max_examples "$EVAL_MAX_EXAMPLES" \
    --batch_size "$EVAL_BATCH_SIZE" \
    2>&1 | tee "$OUT_ROOT/eval_ifsr.log"
else
  echo "Skip eval (RUN_EVAL=0)"
fi

echo "=================================================="
echo "DONE"
echo "OUT_ROOT: $OUT_ROOT"
echo "=================================================="
