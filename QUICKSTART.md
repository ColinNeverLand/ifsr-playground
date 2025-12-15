# IFSR Quick Start Guide

Get started with IFSR in 5 steps!

## Prerequisites

- Python 3.10+
- CUDA-capable GPU (recommended: A100 80GB or similar)
- 100GB+ disk space

## Step 1: Installation (5 minutes)

```bash
# Clone repository
git clone https://github.com/yourusername/IFSR-project.git
cd IFSR-project

# Create environment
conda create -n ifsr python=3.10
conda activate ifsr

# Install dependencies
pip install -r requirements.txt

# Install circuit-tracer (local)
cd circuit-tracer
pip install -e .
cd TransformerLens
pip install -e .
cd ../..

# Install IFSR
pip install -e .
```

## Step 2: Prepare Data (2 minutes)

```bash
# Download MNLI dataset (or use your own)
# Expected format: JSONL with fields: premise, hypothesis, label (0/1/2)

# Split into train/val
python src/training/data_utils.py \
    --input data/mnli_train.jsonl \
    --train_output data/train.jsonl \
    --val_output data/val.jsonl \
    --train_ratio 0.95
```

## Step 3: Run Attribution (30 minutes)

```bash
# Analyze 200 samples to identify error edges
python src/attribution/batch_attribution.py \
    --model_path /path/to/your/sft-model \
    --clt_path /path/to/clt \
    --data_path data/validation.jsonl \
    --output_dir outputs/attribution \
    --max_samples 200

# Identify error edges
python src/attribution/analyze_error_edges.py \
    --attribution_dir outputs/attribution \
    --output_path outputs/error_edges.pt \
    --error_threshold 0.2 \
    --correct_threshold 0.15
```

**Expected output**: `error_edges.pt` with ~2000 error edges

## Step 4: Train with IFSR (10 hours for 373k samples)

```bash
# Full training
python src/training/train_ifsr.py \
    --model_path /path/to/base-model \
    --clt_path /path/to/clt \
    --error_edges_path outputs/error_edges.pt \
    --train_data data/train.jsonl \
    --val_data data/val.jsonl \
    --output_dir outputs/ifsr_model \
    --penalty_weight 0.15 \
    --num_epochs 3 \
    --batch_size 4 \
    --gradient_accumulation_steps 2

# Or use the provided script
bash scripts/train_ifsr_full.sh
```

## Step 5: Evaluate (10 minutes)

```bash
# Evaluate on MNLI
python src/evaluation/eval_mnli.py \
    --model_path outputs/ifsr_model/best_model \
    --split matched \
    --batch_size 8

# Expected: ~90% accuracy!
```

## Quick Test (30 minutes total)

Want to verify the method works before committing to full training?

```bash
# Use 5k training samples instead
head -5000 data/train.jsonl > data/train_5k.jsonl

# Train (30 minutes)
python src/training/train_ifsr.py \
    --model_path /path/to/base-model \
    --clt_path /path/to/clt \
    --error_edges_path outputs/error_edges.pt \
    --train_data data/train_5k.jsonl \
    --val_data data/val.jsonl \
    --output_dir outputs/ifsr_quick_test \
    --penalty_weight 0.15 \
    --num_epochs 2

# Expected: ~81% accuracy (vs ~76% baseline)
```

## Troubleshooting

### Out of Memory?

1. Reduce batch size: `--batch_size 2`
2. Increase gradient accumulation: `--gradient_accumulation_steps 4`
3. Use mixed precision (already default)
4. Enable gradient checkpointing in config

### Slow training?

1. Use more GPUs: Set `CUDA_VISIBLE_DEVICES=0,1,2,3`
2. Increase batch size if memory allows
3. Reduce validation frequency

### Attribution accuracy low?

1. Check if CLT matches the model
2. Verify data format (premise, hypothesis, label)
3. Try more attribution samples (--max_samples 500)

## Next Steps

- 📖 Read [METHOD.md](docs/METHOD.md) for detailed explanation
- 📊 Check [RESULTS.md](docs/RESULTS.md) for expected outcomes
- 🔧 Customize [ifsr_config.yaml](configs/ifsr_config.yaml) for your task
- 🎓 Run [examples/quickstart.ipynb](examples/quickstart.ipynb) for interactive tutorial

## Need Help?

- 🐛 Found a bug? [Open an issue](https://github.com/yourusername/IFSR-project/issues)
- 💬 Have questions? [Start a discussion](https://github.com/yourusername/IFSR-project/discussions)
- 📧 Contact: your.email@example.com

---

**Happy training! 🚀**
