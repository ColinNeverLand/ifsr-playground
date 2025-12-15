# IFSR-project



- 更完整的中文说明与排错：见 `docs/USAGE_GUIDE_CN.md`
- 一键单轮流程脚本：`scripts/run_task_ifsr_pipeline.sh`

---

## 0. 你需要准备什么

### 0.1 环境安装

```bash
conda create -n ifsr python=3.10
conda activate ifsr
cd /path/to/IFSR-project
bash install_dependencies.sh
```

### 0.2 你需要提供的本地资源（路径因人而异）

- **LLM 权重目录**（HF 格式）：例如 `MODEL_PATH=/data/workspace/models/gemma-2-2b` 或你自己的 `best_model/`
- **CLT（cross-layer 格式，可用于归因/训练）**：目录内应包含 `W_enc_*.safetensors` 与 `W_dec_*.safetensors`
- **数据集路径**：下载/准备好数据后，只需要把路径通过环境变量或命令行参数传入即可（见下文）。  

#### 数据格式要求（下载任何新任务/新数据集后都按这个来）

**A) raw MNLI JSONL（推荐用于 `scripts/run_task_ifsr_pipeline.sh` 与 `train_ifsr.py`）**
- 文件是 `.jsonl`，一行一个样本：
  - `premise`：字符串
  - `hypothesis`：字符串
  - `label`：整数 `0|1|2`（0=entailment, 1=neutral, 2=contradiction）

**B) LLaMAFactory JSONL（用于切分/转换，或 CLT finetune）**
- 文件是 `.jsonl`，一行一个样本：
  - `instruction`：字符串
  - `input`：字符串（通常包含 Premise/Hypothesis 行）
  - `output`：字符串（`entailment|neutral|contradiction`）

**路径怎么指定**
- 单轮一键脚本：通过环境变量传入（见 1.2）
- 归因：`batch_mnli_attribution.py --data_format mnli|llamafactory --data_path /abs/path/to/*.jsonl`
- 训练：`train_ifsr.py --train_data /abs/path/train.jsonl --val_data /abs/path/val.jsonl`

---

## 1. 一键跑通（单轮：划分归因集 → 找错误边 → baseline vs IFSR → 评估）

脚本：`scripts/run_task_ifsr_pipeline.sh`

它做的事：
1) 从训练集切 `ATTR_SIZE` 条做归因（attribution set），其余做训练集（train_remaining）
2) 归因（产出 `attribution_graphs.pt`）
3) 错误边统计（语义化统计）
4) 语义边 → 训练边（只保留 **F→F**，忽略 pos，丢弃 E/T/L）
5) 训练 baseline（λ=0）与 IFSR（λ>0）两套模型
6) 可选评估

### 1.1 最小运行

```bash
bash scripts/run_task_ifsr_pipeline.sh
```

### 1.2 推荐运行（显式指定路径 + 输出目录隔离）

```bash
MODEL_PATH=/data/workspace/models/gemma-2-2b \
CLT_PATH=/data/workspace/models/clt-gemma-2-2b-426k \
TRAIN_JSONL="/abs/path/to/train.jsonl" \
VAL_JSONL="/abs/path/to/validation_matched.jsonl" \
OUT_ROOT="/data/xhl/IFSR_runs/iter1_$(date +%Y%m%d_%H%M%S)" \
ATTR_SIZE=500 \
ATTR_MAX_FEATURE_NODES=100 \
ATTR_MAX_N_LOGITS=5 \
ERROR_THRESHOLD=0.1 \
CORRECT_THRESHOLD=0.05 \
MIN_COUNT=1 \
PENALTY_WEIGHT=0.1 \
EPOCHS=1 \
BATCH_SIZE=1 \
GRAD_ACC=4 \
bash scripts/run_task_ifsr_pipeline.sh
```

输出都在 `OUT_ROOT/`，不会污染仓库目录。

---

## 2. 手动跑（每一步对应哪个脚本/命令）

如果你不想用一键脚本，也可以按下面顺序手动跑。

### 2.1 归因（产出归因图）

脚本：`src/attribution/batch_mnli_attribution.py`

```bash
python src/attribution/batch_mnli_attribution.py \
  --model_path /path/to/model \
  --model_tag mymodel \
  --clt_path /path/to/clt \
  --data_format mnli \
  --data_path /path/to/attr.jsonl \
  --max_samples 500 \
  --max_feature_nodes 100 \
  --max_n_logits 5 \
  --output_dir /path/to/out_attr \
  --device cuda
```

低显存时建议加：
- `--low_memory --low_memory_profile tiny|small|medium`

### 2.2 错误边统计（推荐：drop_pos + feature_only）

脚本：`src/attribution/analyze_error_edges.py`

```bash
python src/attribution/analyze_error_edges.py \
  --input_dir /path/to/out_attr/mymodel_validation_matched \
  --output_dir /path/to/out_edges \
  --error_threshold 0.1 \
  --correct_threshold 0.05 \
  --min_count 1 \
  --drop_pos \
  --feature_only
```

产出：
- `error_edges.pt`（语义化 edge id 版本）
- `error_edges.json`

### 2.3 语义边 → 训练边（feature-index）

脚本：`src/attribution/convert_semantic_edges_to_training_edges.py`

```bash
python src/attribution/convert_semantic_edges_to_training_edges.py \
  --input_pt /path/to/out_edges/error_edges.pt \
  --output_pt /path/to/out_edges/train_error_edges.pt \
  --d_transcoder 16384 \
  --n_layers 26
```

### 2.4 IFSR 训练（加载 train_error_edges.pt）

脚本：`src/training/train_ifsr.py`

```bash
python src/training/train_ifsr.py \
  --model_path /path/to/model \
  --clt_path /path/to/clt \
  --error_edges_path /path/to/out_edges/train_error_edges.pt \
  --train_data /path/to/train.jsonl \
  --val_data /path/to/val.jsonl \
  --output_dir /path/to/out_ifsr \
  --penalty_weight 0.1 \
  --batch_size 1 \
  --gradient_accumulation_steps 4 \
  --learning_rate 2e-5 \
  --num_epochs 1 \
  --max_steps 2000
```

---

## 3. 关键超参数：怎么调、含义是什么

### 3.1 归因阶段（batch_mnli_attribution.py）

- `--max_feature_nodes`：归因图最多保留多少 feature 节点。越大越细但越耗显存/时间。
- `--max_n_logits`：归因时考虑的 top logits 数。越大越容易出现大量 *→logit 边（诊断用）。
- `--low_memory --low_memory_profile`：降低图规模以节省显存（会牺牲细节）。

### 3.2 错误边阶段（analyze_error_edges.py）

- `--error_threshold`：边在**错误样本**中出现频率阈值（例如 0.1 表示 ≥10% 的错误样本出现）。
- `--correct_threshold`：边在**正确样本**中允许的最大频率（例如 0.05）。
- `--min_count`：最低出现次数。
- `--drop_pos`：去掉 position，使跨样本统计更稳定（更适合训练）。
- `--feature_only`：只保留 **F→F**（当前训练实现可直接用）。

### 3.3 训练阶段（train_ifsr.py）

- `--penalty_weight`：λ，EdgePenalty 权重。越大约束越强，但可能伤害任务性能。
- `--batch_size`、`--gradient_accumulation_steps`：有效 batch = batch_size × grad_acc。
- `--max_steps`：最大训练步数（按 optimizer step），用于快速实验（例如 2000 steps）。

---

## 4. 多轮迭代怎么做（Mi/Ci：模型与 CLT 的交替更新）

我们用下标表示轮次：
- **Mi**：第 i 轮 IFSR 模型（LLM 权重目录）
- **Ci**：第 i 轮 CLT（cross-layer 格式目录，用于归因与训练计算 feature）

推荐的迭代流程（避免数据泄露）：

### 4.1 数据切分策略（每一轮都保持一致）

- 从训练集切：
  - `attr`：只用于归因找边
  - `train`：只用于训练
  - `val`：只用于选最优模型/早停
- `test`：只用于最终评估，不参与任何阈值/选模

### 4.2 第 i 轮 → 第 i+1 轮

1) 用 **(Mi, Ci)** 在 `attr` 上归因并统计错误边（建议 `--drop_pos --feature_only`）
2) 把语义边转换成训练边 `train_error_edges.pt`
3) 用 **Mi 初始化** 训练得到 **Mi+1**：
   - `train_ifsr.py --model_path Mi --clt_path Ci --error_edges_path train_error_edges.pt ...`
4) （可选但推荐）用 **Mi+1** 微调 CLT 得到 **Ci+1**，用于下一轮归因与训练：
   - `clt-training/sparsify` 微调 SAE（常见只训 last8 层）
   - `src/clt/sae_to_clt.py` 把 SAE 目录转换为 `W_enc/W_dec`
   - 合并到 base cross-layer CLT，得到新的 `Ci+1`

### 4.3 重要：CLT 合并的正确姿势（避免 index_add_ 维度崩溃）

cross-layer CLT 的 `W_dec_{layer}` 形状通常是：
- `W_dec_{layer}: [d_transcoder, (n_layers-layer), d_model]`

而从 SAE 转出来的 decoder 往往只有 `n_targets=1`（只对应本层输出）。
如果你把 `(…,1,…)` 直接覆盖到 cross-layer CLT，会导致归因阶段触发 `index_add_` 维度不匹配并“全失败”。

本仓库提供两种安全做法：
- **做法 A（推荐）**：只覆盖 `W_enc/b_enc/b_dec`；`W_dec` 仅替换 `[:,0,:]`（保留 base 的跨层 target 维度）。
  - 你可以参考我们跑过的模板脚本：`/data/xhl/IFSR_runs/iter2_20251214_120701/03_convert_merge_clt.sh`
- **做法 B**：`src/clt/sae_to_clt.py --template_clt /path/to/base_clt`（会对齐 dtype/形状）

---

## 5. 推荐的 run 目录组织方式（多轮迭代强烈建议）

不要在仓库目录里直接堆输出，建议每轮一个独立目录，例如：

```bash
RUN_DIR=/data/xhl/IFSR_runs/iterN_$(date +%Y%m%d_%H%M%S)
mkdir -p "$RUN_DIR"
```

并把每轮的产物固定放在该目录下（模型、CLT、归因、错误边、训练日志、评估日志等）。

你可以直接参考我们已经跑过的完整模板目录：`/data/xhl/IFSR_runs/iter2_20251214_120701/`（含 01-06 六步脚本）。

---

## 6. 常见坑（最容易导致“跑不通”的点）

1) **归因 OOM**：降低 `--max_feature_nodes/--max_n_logits` 或启用 `--low_memory`。
2) **错误边全为空**：通常是归因阶段有效样本太少/全失败；先看 `out_attr/*/stats.json` 是否 `total_samples>0`。
3) **`index_add_` 维度报错**：99% 是 CLT 合并把 `W_dec` target 维度弄坏了；按第 4.3 节修复。

---

## 7. 入口文件索引

- 安装：`install_dependencies.sh`
- 一键单轮：`scripts/run_task_ifsr_pipeline.sh`
- 归因：`src/attribution/batch_mnli_attribution.py`
- 错误边：`src/attribution/analyze_error_edges.py`
- 语义边→训练边：`src/attribution/convert_semantic_edges_to_training_edges.py`
- IFSR 训练：`src/training/train_ifsr.py`
- 评估：`src/evaluation/eval_mnli.py`
- CLT SAE→CLT：`src/clt/sae_to_clt.py`

---

## License

MIT（见 `LICENSE`）
