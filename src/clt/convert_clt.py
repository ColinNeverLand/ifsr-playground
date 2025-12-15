#!/usr/bin/env python
import argparse
import os

import torch
from safetensors.torch import safe_open

from sparsify.config import SparseCoderConfig
from sparsify.sparse_coder import SparseCoder


def load_enc_tensors(path: str, layer_idx: int):
    """从 W_enc_i.safetensors 中取出 encoder 权重和 bias、decoder bias。"""
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    with safe_open(path, framework="pt", device="cpu") as f:
        W_enc = f.get_tensor(f"W_enc_{layer_idx}")   # (num_latents, d_in)
        b_dec = f.get_tensor(f"b_dec_{layer_idx}")   # (d_in,)
        b_enc = f.get_tensor(f"b_enc_{layer_idx}")   # (num_latents,)
    return W_enc, b_enc, b_dec


def load_dec_tensors(path: str, layer_idx: int):
    """从 W_dec_i.safetensors 中取出 multi-target decoder 权重。"""
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    with safe_open(path, framework="pt", device="cpu") as f:
        W_dec = f.get_tensor(f"W_dec_{layer_idx}")   # (num_latents, n_targets, d_in)
    return W_dec


def convert_layer(
    layer_idx: int,
    src_root: str,
    dst_root: str,
    hidden_size: int,
    k: int,
    device: str = "cpu",
) -> None:
    enc_path = os.path.join(src_root, f"W_enc_{layer_idx}.safetensors")
    dec_path = os.path.join(src_root, f"W_dec_{layer_idx}.safetensors")
    if not (os.path.exists(enc_path) and os.path.exists(dec_path)):
        print(f"[layer {layer_idx}] enc/dec 文件不存在，跳过")
        return

    W_enc_raw, b_enc_raw, b_dec_raw = load_enc_tensors(enc_path, layer_idx)
    W_dec_raw = load_dec_tensors(dec_path, layer_idx)

    # W_enc: (num_latents, d_in)
    if W_enc_raw.shape[1] != hidden_size:
        raise ValueError(
            f"[layer {layer_idx}] W_enc 形状 {tuple(W_enc_raw.shape)} 与 hidden_size={hidden_size} 不匹配"
        )
    num_latents, d_in = W_enc_raw.shape

    # W_dec: (num_latents, n_targets, d_in)
    if (
        len(W_dec_raw.shape) != 3
        or W_dec_raw.shape[0] != num_latents
        or W_dec_raw.shape[2] != d_in
    ):
        raise ValueError(
            f"[layer {layer_idx}] W_dec 形状 {tuple(W_dec_raw.shape)} 与 "
            f"(num_latents={num_latents}, d_in={d_in}) 不匹配"
        )
    _, n_targets, _ = W_dec_raw.shape

    # ef 只作为信息记录，真正决定 latent 维度的是 num_latents
    approx_ef = num_latents / d_in
    expansion_factor = max(1, num_latents // d_in)

    print(
        f"[layer {layer_idx}] d_in={d_in}, num_latents={num_latents}, "
        f"ef≈{approx_ef:.3f}, n_targets={n_targets}, k={k}"
    )

    cfg = SparseCoderConfig(
        # 这是一个跨层 transcoders（CLT）
        transcode=True,
        # 显式指定 num_latents，与原 CLT 一致
        num_latents=num_latents,
        expansion_factor=expansion_factor,
        k=k,
        skip_connection=True,
        normalize_decoder=False,
        normalize_io=False,
        n_targets=n_targets,
        n_sources=0,
        coalesce_topk="none",
        per_source_tied=False,
        secondary_target_tied=False,
    )

    sae = SparseCoder(
        d_in=d_in,
        cfg=cfg,
        device=device,
        dtype=torch.bfloat16,  # 原权重是 bf16
    )

    with torch.no_grad():
        # encoder 权重和 bias
        sae.encoder.weight.copy_(W_enc_raw.to(sae.encoder.weight.dtype))
        sae.encoder.bias.copy_(b_enc_raw.to(sae.encoder.bias.dtype))

        # multi-target decoder：W_decs[t] 对应原来的 W_dec[:, t, :]
        if hasattr(sae, "W_decs"):
            for t in range(n_targets):
                sae.W_decs[t].data.copy_(W_dec_raw[:, t, :].to(sae.W_decs[t].dtype))
            # W_dec 只是别名，后面会打断别名关系
            sae.W_dec = sae.W_decs[0]
        else:
            # 极端情况：没有 W_decs，只创建了 W_dec
            sae.W_dec.data.copy_(W_dec_raw[:, 0, :].to(sae.W_dec.dtype))

        # decoder bias：对所有 target 统一用同一个 b_dec
        if hasattr(sae, "b_decs"):
            for t in range(n_targets):
                sae.b_decs[t].data.copy_(b_dec_raw.to(sae.b_decs[t].dtype))
            sae.b_dec = sae.b_decs[0]
        else:
            sae.b_dec.data.copy_(b_dec_raw.to(sae.b_dec.dtype))

    # 打断共享内存的别名关系，避免 safetensors 报错
    import torch.nn as nn

    if hasattr(sae, "W_decs"):
        sae.W_dec = nn.Parameter(sae.W_decs[0].data.clone())
    if hasattr(sae, "W_skips"):
        sae.W_skip = nn.Parameter(sae.W_skips[0].data.clone())
    if hasattr(sae, "b_decs"):
        sae.b_dec = nn.Parameter(sae.b_decs[0].data.clone())

    out_dir = os.path.join(dst_root, f"model.layers.{layer_idx}")
    sae.save_to_disk(out_dir)
    print(f"[layer {layer_idx}] 转换完成 -> {out_dir}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--src-root",
        type=str,
        required=True,
        help="原 CLT 模型目录（例如 /data/workspace/models/clt-gemma-2-2b-426k）",
    )
    parser.add_argument(
        "--dst-root",
        type=str,
        required=True,
        help="输出目录（例如 /data/workspace/converted_clt_gemma2）",
    )
    parser.add_argument(
        "--hidden-size",
        type=int,
        default=2304,
        help="Gemma2-2B 的 hidden_size（默认 2304）",
    )
    parser.add_argument(
        "--num-layers",
        type=int,
        default=26,
        help="模型层数，Gemma2-2B 默认为 26",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=16,
        help="TopK 的 k（需要与你原 CLT 的配置尽量一致；暂时统一设成一个值）",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help='构建 SparseCoder 时用的设备（"cpu" 或 "cuda"）',
    )
    args = parser.parse_args()

    os.makedirs(args.dst_root, exist_ok=True)
    for layer in range(args.num_layers):
        convert_layer(
            layer_idx=layer,
            src_root=args.src_root,
            dst_root=args.dst_root,
            hidden_size=args.hidden_size,
            k=args.k,
            device=args.device,
        )


if __name__ == "__main__":
    main()