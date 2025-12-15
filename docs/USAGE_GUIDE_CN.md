# IFSR-project 使用指南（开发版）

> 本文基于当前仓库 `/data/xhl/IFSR-project` 的实际脚本实现整理，覆盖：环境、CLT 微调与格式转换、归因、错误边统计、IFSR 训练，以及一键管线脚本。

---

## 0. 你需要准备什么（从 GitHub 拉取后）

### 0.1 硬件/系统
- Linux
- NVIDIA GPU（建议，归因/训练都很吃显存；脚本支持 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 以缓解碎片）

### 0.2 软件/环境
- Conda（推荐 Python 3.10）
- PyTorch + CUDA（版本需与系统/驱动匹配）

### 0.3 需要的本地资源（路径因人而异）
- **LLM 权重目录**：例如 Gemma2 base 或你自己的 SFT 输出目录
- **数据集文件**：例如 MNLI `train.jsonl` / `validation_matched.jsonl` 或 LLaMAFactory 格式 JSONL
- **CLT 权重目录**：
  - circuit-tracer 可用格式：`W_enc_*.safetensors` + `W_dec_*.safetensors`
  - clt-training/sparsify 训练产物（SAE 目录）需要转换（见第 3 节）

---

## 1. 如何配置环境

仓库提供一键安装脚本（会安装 requirements，并 `pip install -e` 安装本地包）。

### 1.1 推荐安装（在仓库根目录）

```bash
conda create -n ifsr python=3.10
conda activate ifsr
cd /path/to/IFSR-project
bash install_dependencies.sh
```

脚本位置：`install_dependencies.sh`。
它会安装并检查：
- `circuit-tracer/`
- `circuit-tracer/TransformerLens/`
- `clt-training/`（sparsify）
- `IFSR-project` 本体

---

## 2. 如何指定 LLM、数据集来微调 CLT（clt-training / sparsify）

### 2.1 现成脚本
脚本：`clt-training/scripts/train_clt_mnli.sh`

它做的是：在 MNLI 上对 CLT 做微调（示例脚本里只训最后 8 层：18-25）。关键参数：
- **LLM/SFT 模型目录**：脚本中第一位置参数（示例是 `.../gemma2_mnli_fullsft_output`）
- **数据集目录**：脚本中第二位置参数（示例是 `hf_mnli_full_clt`）
- **训练层范围**：`--layers 18 19 20 21 22 23 24 25`
- **微调基底**：`--finetune /data/workspace/converted_clt_gemma2_v2`

### 2.2 运行方式

```bash
cd clt-training/scripts
bash train_clt_mnli.sh
```

> 提示：该脚本使用 `torchrun -m sparsify`，并设置了多卡参数与 `PYTORCH_CUDA_ALLOC_CONF`。

---

## 3. 微调后的 CLT 是否需要转换格式？如何转换？

### 3.1 结论
**需要转换**，如果你想在 `circuit-tracer` 的 `load_clt(...)` 中使用 clt-training 的产物。

原因：
- clt-training/sparsify 的产物是 **SAE 目录结构**（例如 `converted_clt_gemma2_v2/layers.18/sae.safetensors`）。
- circuit-tracer 的 `load_clt(clt_path=...)` 期望 **cross_layer_transcoder 格式**：`W_enc_*.safetensors` 和 `W_dec_*.safetensors`。

### 3.2 转换脚本
脚本：`src/clt/sae_to_clt.py`

示例（只转换 18-25 层）：

```bash
/data/xhl/miniconda3/envs/ifsr_test/bin/python src/clt/sae_to_clt.py \
  --src /data/workspace/converted_clt_gemma2_v2 \
  --dst /data/workspace/clt-gemma2-mnli-ft-last8 \
  --layers 18-25
```

输出目录会包含：
- `W_enc_18.safetensors ... W_enc_25.safetensors`
- `W_dec_18.safetensors ... W_dec_25.safetensors`

之后在归因/训练里用：`--clt_path /data/workspace/clt-gemma2-mnli-ft-last8`

---

## 4. 如何选择 CLT 和语言模型做归因，产出归因图？如何指定数据集？

归因脚本：`src/attribution/batch_mnli_attribution.py`

### 4.1 新增能力（你提出的需求）
目前脚本已支持：
- **`--model_path`**：直接指定任意 LLM 权重目录（覆盖 `--model_type` 内置默认路径）
- **`--clt_path`**：指定 transcoder/CLT 路径
- **`--data_path` + `--data_format`**：指定任意 JSONL 数据文件（支持 `mnli` 与 `llamafactory` 两种格式）
- **low_memory 参数可调**：
  - 可直接用 `--max_feature_nodes`、`--max_n_logits`
  - 也可用 `--low_memory --low_memory_profile tiny|small|medium`

> 注意：low_memory 的本质是减少图规模（节点与 logit 数），从而显著降低显存/时间，但统计结果也会更“粗”。

### 4.2 常用参数解释
- `--model_path`: LLM 模型目录（建议明确给出）
- `--clt_path`: CLT 目录（必须是 `W_enc_*.safetensors / W_dec_*.safetensors`）
- `--data_format`: 
  - `mnli`: 需要 JSONL 字段 `premise/hypothesis/label(0/1/2)`
  - `llamafactory`: 需要字段 `instruction/input/output`（output 为 entailment/neutral/contradiction）
- `--max_feature_nodes`: 图中最多特征节点数（越大越细但越耗显存）
- `--max_n_logits`: 参与归因的 top-logits 数（越大越可能出现更多 *->L 边）

### 4.3 归因示例（自定义模型+CLT+数据集）

```bash
/data/xhl/miniconda3/envs/ifsr_test/bin/python src/attribution/batch_mnli_attribution.py \
  --model_path /data/workspace/models/gemma-2-2b \
  --clt_path /data/workspace/models/clt-gemma-2-2b-426k \
  --data_format mnli \
  --data_path "/data/xhl/Interpretable Feature-Space Regularization/mnli_dataset/validation_matched.jsonl" \
  --max_samples 200 \
  --max_feature_nodes 100 \
  --max_n_logits 5 \
  --output_dir outputs/attr_base_clt_base \
  --device cuda
```

产物目录下最重要的是：
- `attribution_graphs.pt`
- `stats.json`

---

## 5. 如何统计错误边？支持多少种设置？

错误边脚本：`src/attribution/analyze_error_edges.py`

### 5.1 当前实现的“过滤/统计算法”（两套）
#### A) 旧算法（不建议）：基于节点编号
文件里保留了 `extract_edges_from_graph/extract_edge_patterns` 逻辑：
- 直接用 adjacency_matrix 的 `(src_idx, dst_idx)` 计数
- **问题**：不同样本的节点编号不对齐（因为 feature 节点由 `selected_features` 动态挑选），跨样本统计会“串台”

#### B) 新算法（推荐）：语义化 ID（F/E/T/L）
当前 `find_error_edges(...)` 使用 `extract_edge_keys_from_graph(...)`：
- 把每条边映射成语义 ID：
  - Feature：`F:layer:pos:feat`
  - Error：`E:layer:pos`
  - Token：`T:pos`
  - Logit：`L:tok_id`
- 用语义 ID 做跨样本计数，稳定可比。

### 5.2 候选边筛选逻辑（你问的“为什么筛很少/很多”核心原因）
在 `find_error_edges` 中，候选边先满足：
- `required_min_count = max(min_count, ceil(error_threshold * n_incorrect))`
- 边必须在错误样本里出现次数 >= `required_min_count`

然后再做最终过滤：
- `error_freq >= error_threshold`
- `correct_freq <= correct_threshold`

因此：
- **错误样本很少（例如 3 个）**：`error_freq` 会很“跳”，单次出现就是 0.33；容易导致大量边入选
- **错误样本较多（例如 42 个）**：`error_threshold=0.2` 意味着边至少出现在约 9 个错误样本里；筛得就会很少

### 5.3 支持的设置项
- `--error_threshold`：错误样本中出现频率阈值
- `--correct_threshold`：正确样本中出现频率上限
- `--min_count`：最低出现次数
- `--layer_range 18-25`：只限制 feature 节点层范围
- `--feature_only`：只保留 F->F（会丢弃 E/T/L 相关边）

示例：

```bash
/data/xhl/miniconda3/envs/ifsr_test/bin/python src/attribution/analyze_error_edges.py \
  --input_dir outputs/attr_base_clt_base/base_validation_matched \
  --output_dir outputs/edges_base \
  --error_threshold 0.1 \
  --correct_threshold 0.05 \
  --min_count 1 \
  --feature_only \
  --layer_range 18-25
```

输出：
- `error_edges.json`
- `error_edges.pt`（语义化 ID 版本：edge_ids/edge_weights/edge_info）

---

## 6. 训练阶段能否“直接用 logit 边 / error 边”？

### 6.1 当前实现的结论（很重要）
当前 IFSR 训练（`src/training/train_ifsr.py` + `src/training/edge_penalty_loss.py`）的 penalty 定义在 **CLT 的 feature space**：
- 训练时只计算各层最后一个 token 的中间激活
- 用 CLT encoder 把激活编码成 feature activation
- penalty = Σ (feature[src] * feature[dst]) * weight

因此：
- **可以直接用于训练的边：只有 feature-feature（F->F）边**，且需要落到 flatten 后的 feature index。
- **logit 边（*->L / L->*）**：当前实现里没有“logit 节点激活”的定义，也没有把 logit 纳入 penalty；
  你如果想用 logit 边，需要改训练目标（例如把 penalty 定义在 logits / token 概率上，或定义 feature->logit 的映射）。
- **error 节点边（E->* / *->E）**：同理，训练阶段没有构造 error node 的激活表示；若要用需要另定义“error 节点值”并加入 penalty。

### 6.2 是否“可以用但不建议”？
严格来说：**目前不是“不建议”，而是“没有实现/无法直接用”**。
要支持 logit/error 边，需要扩展训练代码：
- 定义这些节点在训练时的数值（logit / residual error / token 等）
- 定义 penalty 如何作用于这些数值
- 明确是否会与 CE loss 冲突（例如直接惩罚某些 logits 可能引入副作用）

工程建议：
- **先把训练目标限定为 F->F**（稳定、可解释、与当前 EdgePenaltyLoss 直接对接）
- logit/error 边可以作为“诊断指标/可视化”存在，但不作为训练 penalty 的直接输入

---

## 7. 如何运行 IFSR 训练？怎么指定超参数？怎么加载错误边？

训练脚本：`src/training/train_ifsr.py`

### 7.1 训练输入格式（关键）
当前 `train_ifsr.py` 期望的错误边文件格式为：

```python
{
  "error_edges": LongTensor[N,2],
  "edge_weights": FloatTensor[N],
}
```

而 `analyze_error_edges.py` 输出的是语义化 ID（`edge_ids`）。

### 7.2 语义错误边 -> 训练错误边的转换
新增转换脚本：`src/attribution/convert_semantic_edges_to_training_edges.py`

它会：
- 只保留 `F:* -> F:*`
- 忽略 pos（兼容 `F:layer:pos:feat` 和 `F:layer:feat`）
- 丢弃任何包含 `E/T/L` 的边
- 将 feature 映射到 flatten index：`idx = layer * d_transcoder + feat`

示例：

```bash
python src/attribution/convert_semantic_edges_to_training_edges.py \
  --input_pt outputs/edges_base/error_edges.pt \
  --output_pt outputs/edges_base/train_error_edges.pt \
  --d_transcoder 16384 \
  --n_layers 26
```

### 7.3 训练命令示例

```bash
python src/training/train_ifsr.py \
  --model_path /data/workspace/models/gemma-2-2b \
  --clt_path /data/workspace/models/clt-gemma-2-2b-426k \
  --error_edges_path outputs/edges_base/train_error_edges.pt \
  --train_data /path/to/train.jsonl \
  --val_data /path/to/validation_matched.jsonl \
  --output_dir outputs/ifsr_run_01 \
  --penalty_weight 0.1 \
  --batch_size 1 \
  --gradient_accumulation_steps 4 \
  --num_epochs 1 \
  --learning_rate 2e-5
```

超参数来自 `argparse`（见 `train_ifsr.py` 末尾）：
- `--penalty_weight`：λ
- `--batch_size`、`--gradient_accumulation_steps`、`--learning_rate`、`--num_epochs`

---

## 8. 便捷需求：Base Gemma2B + Base CLT + 新任务的端到端管线脚本

你提出的需求：
- 从 base gemma2b + 配套 base clt 出发
- 在训练集中划分一部分作为“归因集”
- 在归因集上找错误边
- 做两次训练：baseline（不加 penalty） vs IFSR（加 penalty）
- 最后跑测试/评估

仓库新增一键脚本：`scripts/run_task_ifsr_pipeline.sh`

### 8.1 运行方式（最小）

```bash
bash scripts/run_task_ifsr_pipeline.sh
```

### 8.2 用环境变量覆盖关键设置（推荐）

```bash
MODEL_PATH=/data/workspace/models/gemma-2-2b \
CLT_PATH=/data/workspace/models/clt-gemma-2-2b-426k \
TRAIN_JSONL="/data/xhl/Interpretable Feature-Space Regularization/mnli_dataset/train.jsonl" \
VAL_JSONL="/data/xhl/Interpretable Feature-Space Regularization/mnli_dataset/validation_matched.jsonl" \
ATTR_SIZE=500 \
ERROR_THRESHOLD=0.1 \
CORRECT_THRESHOLD=0.05 \
MIN_COUNT=1 \
ATTR_MAX_FEATURE_NODES=100 \
ATTR_MAX_N_LOGITS=5 \
PENALTY_WEIGHT=0.1 \
OUT_ROOT=/data/xhl/IFSR-project/outputs/pipeline_demo \
bash scripts/run_task_ifsr_pipeline.sh
```

### 8.3 脚本做了什么
1）随机划分 `ATTR_SIZE` 条作为归因集，其余作为训练集
2）对归因集跑归因（`batch_mnli_attribution.py`）
3）统计语义错误边（`analyze_error_edges.py`）
4）把语义错误边转换成训练可用的 feature-index（`convert_semantic_edges_to_training_edges.py`）
5）训练 baseline（penalty_weight=0，使用空错误边文件）
6）训练 IFSR（penalty_weight>0，加载转换后的训练边）
7）可选：`eval_mnli.py` 分别评估 baseline 和 IFSR

---

## 9. 常见坑与建议
- **归因数据集上错误样本太少**：阈值筛选会非常不稳定；建议在验证集/测试集上做错误边统计，或降低 `error_threshold`。
- **logit 边很多**：`max_n_logits` 越大，越容易产生大量 *->L；若你最终要训练用边，建议直接使用 `--feature_only` 或在转换时只保留 F->F。
- **显存不足（OOM）**：先降低 `--max_feature_nodes` 与 `--max_n_logits`；必要时在归因使用 `--low_memory_profile tiny/small`。

---

## 10. 相关入口文件索引
- 环境安装：`install_dependencies.sh`
- CLT 微调：`clt-training/scripts/train_clt_mnli.sh`
- SAE -> CLT：`src/clt/sae_to_clt.py`
- 归因：`src/attribution/batch_mnli_attribution.py`
- 错误边：`src/attribution/analyze_error_edges.py`
- 语义边 -> 训练边：`src/attribution/convert_semantic_edges_to_training_edges.py`
- IFSR 训练：`src/training/train_ifsr.py`、`src/training/edge_penalty_loss.py`
- 评估：`src/evaluation/eval_mnli.py`
- 一键管线：`scripts/run_task_ifsr_pipeline.sh`
