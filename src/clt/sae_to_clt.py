#!/usr/bin/env python
"""
将 sparsify 训练得到的 SAE 格式 CLT（例如 converted_clt_gemma2_v2）
转换回 circuit-tracer / cross_layer_transcoder 使用的 W_enc_*.safetensors 格式。

使用场景：
  - 你已经通过 clt-training 在某个 SAE 目录（如 /data/workspace/converted_clt_gemma2_v2）
    上做过微调（--finetune 这个目录）
  - 希望在 IFSR / circuit-tracer 的归因与训练中使用这份「微调后的 CLT」

输出：
  - 在 --dst 目录下生成：
      W_enc_0.safetensors, W_enc_1.safetensors, ..., W_enc_{L-1}.safetensors
    每个文件里包含：
      W_enc_{i}: (num_latents, d_in)
      b_enc_{i}: (num_latents,)
      b_dec_{i}: (d_in,)
      W_dec_{i}: (num_latents, n_targets, d_in)

然后可以用：
  from circuit_tracer.transcoder.cross_layer_transcoder import load_clt
  clt = load_clt(clt_path=/data/workspace/clt-gemma2-mnli-ft-last8, ...)
"""

import argparse
import os
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from sparsify.sparse_coder import SparseCoder


def parse_layer_dirs(src: Path):
    """
    自动识别层目录：
    - 支持 `layers.0/` 或 `model.layers.0/` 这种命名
    """
    candidates = []
    for child in src.iterdir():
        if not child.is_dir():
            continue
        name = child.name
        if name.startswith("layers.") or name.startswith("model.layers."):
            try:
                idx_str = name.split(".")[-1]
                layer_idx = int(idx_str)
            except ValueError:
                continue
            candidates.append((layer_idx, child))

    candidates.sort(key=lambda x: x[0])
    return candidates


def convert_layer(layer_idx: int, layer_dir: Path, dst_root: Path, template_root: Path | None = None):
    """
    将单层 SAE (cfg.json + sae.safetensors) 转成 W_enc_i.safetensors。
    """
    print(f"[layer {layer_idx}] 从 {layer_dir} 读取 SAE...")
    sae = SparseCoder.load_from_disk(layer_dir, device="cpu", decoder=True)

    # encoder: Linear(d_in -> num_latents)
    enc_w = sae.encoder.weight.detach().cpu()  # (num_latents, d_in)
    enc_b = sae.encoder.bias.detach().cpu()  # (num_latents,)

    # decoder: 可能是单 target (W_dec) 也可能是 multi-target (W_decs)
    if hasattr(sae, "W_decs") and sae.W_decs is not None and len(sae.W_decs) > 0:
        w_decs = [w.detach().cpu() for w in sae.W_decs]  # 每个 (num_latents, d_in)
    else:
        # 退化情况：只有一个 decoder
        w_decs = [sae.W_dec.detach().cpu()]

    num_targets = len(w_decs)
    num_latents, d_in = w_decs[0].shape

    # 叠成 (num_latents, n_targets, d_in)
    dec_w = torch.stack(w_decs, dim=1)  # (num_latents, n_targets, d_in)

    # decoder bias：多 target 的情况下，原转换是把同一个 b_dec 复制到所有 target
    if hasattr(sae, "b_decs") and sae.b_decs is not None and len(sae.b_decs) > 0:
        dec_b = sae.b_decs[0].detach().cpu()
    else:
        dec_b = sae.b_dec.detach().cpu()

    print(
        f"[layer {layer_idx}] d_in={d_in}, num_latents={num_latents}, "
        f"n_targets={num_targets}"
    )

    # 若给了 template_clt：尽量对齐 dtype / cross-layer decoder 形状
    # 背景：cross_layer_transcoder 期望 W_dec_{layer} 的第二维为 (n_layers-layer)，
    # 但很多 sparsify SAE 只会给到 n_targets=1（仅本层输出）。如果直接覆盖，会在
    # CrossLayerTranscoder.compute_reconstruction 里触发 index_add_ 的维度不匹配错误。
    template_enc_dtype = None
    template_dec = None
    if template_root is not None:
        enc_tpl = template_root / f"W_enc_{layer_idx}.safetensors"
        dec_tpl = template_root / f"W_dec_{layer_idx}.safetensors"
        if enc_tpl.exists():
            try:
                tpl_sd = load_file(str(enc_tpl), device="cpu")
                # 取任意一个 tensor dtype（通常 bf16）
                template_enc_dtype = next(iter(tpl_sd.values())).dtype
            except Exception:
                template_enc_dtype = None
        if dec_tpl.exists():
            try:
                tpl_sd = load_file(str(dec_tpl), device="cpu")
                template_dec = tpl_sd.get(f"W_dec_{layer_idx}", None)
            except Exception:
                template_dec = None

    if template_enc_dtype is not None:
        enc_w = enc_w.to(template_enc_dtype)
        enc_b = enc_b.to(template_enc_dtype)
        dec_b = dec_b.to(template_enc_dtype)
        dec_w = dec_w.to(template_enc_dtype)

    if template_dec is not None:
        # template_dec: (num_latents, n_targets_template, d_in)
        if template_dec.ndim == 3 and template_dec.shape[0] == dec_w.shape[0] and template_dec.shape[2] == dec_w.shape[2]:
            if template_dec.shape[1] != dec_w.shape[1]:
                # 用 template 形状承载，优先把“本层输出”(offset=0) 替换掉；其余保持 template
                merged = template_dec.clone().to(dec_w.dtype)
                merged[:, : min(merged.shape[1], dec_w.shape[1]), :] = dec_w[:, : min(merged.shape[1], dec_w.shape[1]), :]
                dec_w = merged

    # encoder + bias + decoder bias -> W_enc_i.safetensors
    enc_path = dst_root / f"W_enc_{layer_idx}.safetensors"
    enc_tensors = {
        f"W_enc_{layer_idx}": enc_w,  # (num_latents, d_in)
        f"b_enc_{layer_idx}": enc_b,  # (num_latents,)
        f"b_dec_{layer_idx}": dec_b,  # (d_in,)
    }

    save_file(enc_tensors, str(enc_path))

    # decoder 权重单独写成 W_dec_i.safetensors，便于 lazy_decoder 按层按需加载
    dec_path = dst_root / f"W_dec_{layer_idx}.safetensors"
    dec_tensors = {f"W_dec_{layer_idx}": dec_w}
    save_file(dec_tensors, str(dec_path))

    print(f"[layer {layer_idx}] 已写入 {enc_path} 和 {dec_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--src",
        type=str,
        required=True,
        help="SAE 目录，例如 /data/workspace/converted_clt_gemma2_v2",
    )
    parser.add_argument(
        "--dst",
        type=str,
        required=True,
        help="输出 CLT 目录，例如 /data/workspace/clt-gemma2-mnli-ft-last8",
    )
    parser.add_argument(
        "--layers",
        type=str,
        default=None,
        help="可选，只转换指定层，例如 '18-25' 或 '0,1,2,3'；默认：自动检测全部层",
    )
    parser.add_argument(
        "--template_clt",
        type=str,
        default=None,
        help="可选：提供一个已存在的 CLT（通常是 base CLT）目录，用来对齐 dtype / cross-layer W_dec 形状。",
    )
    args = parser.parse_args()

    src = Path(args.src)
    dst = Path(args.dst)
    dst.mkdir(parents=True, exist_ok=True)
    template_root = Path(args.template_clt) if args.template_clt else None
    if template_root is not None and not template_root.exists():
        raise FileNotFoundError(f"template_clt 目录不存在: {template_root}")

    if not src.exists():
        raise FileNotFoundError(f"src 目录不存在: {src}")

    # 解析需要转换的层
    auto_layers = parse_layer_dirs(src)
    if not auto_layers:
        raise RuntimeError(f"在 {src} 下没有找到类似 layers.N 或 model.layers.N 的目录")

    if args.layers is None:
        target_layers = {idx for idx, _ in auto_layers}
    else:
        # 支持 "18-25" 或 "0,1,2,3"
        if "-" in args.layers:
            a, b = args.layers.split("-")
            target_layers = set(range(int(a), int(b) + 1))
        else:
            target_layers = {int(x) for x in args.layers.split(",") if x}

    print(f"源目录: {src}")
    print(f"目标目录: {dst}")
    print(f"将转换层: {sorted(target_layers)}")

    for layer_idx, layer_dir in auto_layers:
        if layer_idx not in target_layers:
            continue
        convert_layer(layer_idx, layer_dir, dst, template_root=template_root)

    print("\n✅ SAE -> CLT 转换完成，可以在 IFSR / circuit-tracer 中使用该 CLT：")
    print(f"   clt_path = \"{dst}\"")


if __name__ == "__main__":
    main()

