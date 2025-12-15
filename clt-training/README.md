# CLT训练模块

本模块提供Cross-Layer Transcoder (CLT)的训练功能。

## 📂 目录结构

```
clt-training/
├── sparsify/              # sparsify训练框架
│   ├── __main__.py        # 训练入口
│   ├── config.py          # 配置类
│   ├── trainer.py         # 训练器
│   ├── sparse_coder.py    # SparseCoder模型
│   └── ...
├── scripts/               # 训练脚本
│   └── train_clt_mnli.sh  # MNLI CLT训练脚本
├── configs/               # 配置文件
│   └── clt_mnli.yaml      # MNLI训练配置
├── data_prep/             # 数据准备
│   └── prepare_mnli.py    # MNLI数据准备
└── README.md              # 本文件
```

## 🚀 快速开始

### 1. 准备数据

```bash
# 准备MNLI训练数据
python clt-training/data_prep/prepare_mnli.py \
    --input_dir ./data/mnli \
    --output_dir ./data/mnli_clt_dataset
```

### 2. 训练CLT

```bash
# 使用提供的脚本
bash clt-training/scripts/train_clt_mnli.sh

# 或者自定义训练
python -m clt-training.sparsify \
    --model google/gemma-2-2b \
    --dataset ./data/mnli_clt_dataset \
    --layers 18..25 \
    --num-latents 16384 \
    --n-targets 26 \
    --expansion-factor 64 \
    --k 16 \
    --optimizer adam8 \
    --batch-size 1 \
    --output-dir ./outputs/clt
```

### 3. 转换格式

```bash
# 转换为circuit-tracer格式
python src/clt/convert_clt.py \
    --src ./outputs/clt \
    --dst ./outputs/clt_converted \
    --model-name gemma-2-2b \
    --hidden-size 2304 \
    --k 16
```

## 📖 训练参数说明

### 核心参数

| 参数 | 说明 | 推荐值 | 备注 |
|------|------|--------|------|
| `--model` | 基座模型 | `google/gemma-2-2b` | HF模型路径 |
| `--dataset` | 训练数据集 | `./data/mnli_clt_dataset` | HF Dataset格式 |
| `--layers` | 训练层范围 | `18..25` | 最后8层 |
| `--num-latents` | 潜在维度 | `16384` | 特征空间大小 |
| `--n-targets` | 跨层连接数 | `26` | 解码器目标数 |
| `--k` | 稀疏度 | `16` | Top-K激活 |
| `--expansion-factor` | 扩展因子 | `64` | 内存优化 |
| `--optimizer` | 优化器 | `adam8` | 内存高效 |
| `--batch-size` | 批大小 | `1` | 根据显存调整 |

### 高级参数

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--learning-rate` | 学习率 | `3e-4` |
| `--warmup-steps` | 预热步数 | `1000` |
| `--max-steps` | 最大步数 | `100000` |
| `--save-every` | 保存间隔 | `10000` |
| `--log-every` | 日志间隔 | `100` |

## 🔧 配置文件

### YAML配置示例

```yaml
# clt-training/configs/clt_mnli.yaml

model:
  name: google/gemma-2-2b
  layers: [18, 19, 20, 21, 22, 23, 24, 25]

clt:
  num_latents: 16384
  n_targets: 26
  k: 16
  expansion_factor: 64

training:
  optimizer: adam8
  learning_rate: 3e-4
  batch_size: 1
  gradient_accumulation_steps: 4
  max_steps: 100000
  warmup_steps: 1000

data:
  dataset_path: ./data/mnli_clt_dataset
  max_length: 512

output:
  output_dir: ./outputs/clt_mnli
  save_every: 10000
  log_every: 100
```

## 📊 训练输出

训练完成后，会生成以下文件：

```
outputs/clt/
├── W_enc_0.safetensors     # 层0编码器
├── W_dec_0.safetensors     # 层0解码器
├── W_enc_1.safetensors
├── W_dec_1.safetensors
├── ...
├── W_enc_7.safetensors
├── W_dec_7.safetensors
└── config.json             # 训练配置
```

每个safetensors文件包含：
- `W_enc_i`: 编码器权重 `[num_latents, d_in]`
- `b_enc_i`: 编码器偏置 `[num_latents]`
- `W_dec_i`: 解码器权重 `[num_latents, n_targets, d_in]`
- `b_dec_i`: 解码器偏置 `[d_in]`

## 🔄 与IFSR集成

### 完整流程

```bash
# 1. 训练CLT
bash clt-training/scripts/train_clt_mnli.sh

# 2. 转换格式
python src/clt/convert_clt.py \
    --src ./outputs/clt \
    --dst ./outputs/clt_converted

# 3. 运行归因
python src/attribution/batch_attribution.py \
    --clt_path ./outputs/clt_converted \
    --output_dir ./outputs/attribution

# 4. 识别错误边
python src/attribution/analyze_error_edges.py \
    --attribution_dir ./outputs/attribution \
    --output_path ./outputs/error_edges.pt

# 5. IFSR训练
python src/training/train_ifsr.py \
    --clt_path ./outputs/clt_converted \
    --error_edges_path ./outputs/error_edges.pt \
    ...
```

## 🛠️ 故障排除

### OOM (Out of Memory)

如果遇到显存不足：

1. **减少batch_size**: `--batch-size 1`
2. **增加梯度累积**: `--gradient-accumulation-steps 8`
3. **减少层数**: `--layers 21..25` (只训4层)
4. **降低expansion_factor**: `--expansion-factor 32`
5. **使用更小的num_latents**: `--num-latents 8192`

### 训练不稳定

1. **降低学习率**: `--learning-rate 1e-4`
2. **增加warmup**: `--warmup-steps 2000`
3. **使用不同优化器**: `--optimizer signum`

### 格式转换失败

确保：
1. 所有层的文件都存在
2. hidden_size与模型匹配
3. 有足够的磁盘空间

## 📚 参考文档

- [sparsify框架文档](https://github.com/anthropics/sae-training)
- [CLT原理说明](../docs/METHOD.md#cross-layer-transcoder)
- [格式转换指南](../docs/CLT_GUIDE.md#格式转换方案)

## 🎯 性能基准

在A100 80GB GPU上的训练速度：

| 配置 | 速度 | 显存占用 | 预计时间 |
|------|------|----------|----------|
| 8层, EF=64, BS=1 | ~0.5 it/s | ~45GB | ~8小时 |
| 4层, EF=64, BS=2 | ~0.8 it/s | ~60GB | ~5小时 |
| 8层, EF=32, BS=2 | ~0.6 it/s | ~50GB | ~7小时 |

## ⚠️ 注意事项

1. **CLT训练是计算密集型任务**，需要大量GPU资源
2. **建议在高性能GPU上训练** (A100, H100)
3. **训练时间较长**，通常需要6-10小时
4. **定期检查checkpoint**，避免训练中断造成损失
5. **保存好训练好的CLT**，避免重复训练

## 📄 License

本模块基于Anthropic的sparsify框架，遵循Apache 2.0许可证。
