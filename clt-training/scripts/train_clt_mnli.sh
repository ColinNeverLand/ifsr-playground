#!/usr/bin/env bash
set -e

# 1. 激活 IFSR 环境
source /data/xhl/miniconda3/bin/activate IFSR

# 2. 在 MNLI 上微调原 CLT（只训最后 8 层，使用 signum 优化器）
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 \
nohup torchrun --nproc_per_node=6 --master_port=29520 -m sparsify \
  /data/xhl/llamafactory_workspace/gemma2_mnli_fullsft_output \
  "/data/xhl/Interpretable Feature-Space Regularization/mnli_dataset/hf_mnli_full_clt" \
  --ctx_len 512 \
  --transcode True \
  --batch_size 1 \
  --num_latents 16384 \
  --k 16 \
  --layers 18 19 20 21 22 23 24 25 \
  --cross_layer 0 \
  --skip_connection True \
  --coalesce_topk none \
  --topk_coalesced False \
  --post_encoder_scale False \
  --train_post_encoder True \
  --normalize_io False \
  --loss_fn kl-fvu \
  --kl_coeff 0.0 \
  --filter_bos True \
  --remove_first_token True \
  --optimizer signum \
  --lr 5e-3 \
  --lr_warmup_steps 0 \
  --tp 1 \
  --save_every 5000 \
  --finetune /data/workspace/converted_clt_gemma2_v2 \
  --run_name gemma2-mnli-ft-clt-last8layers-signum \
  --log_to_wandb False \
  > clt_training.log 2>&1 &