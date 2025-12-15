#!/usr/bin/env python
"""convert_semantic_edges_to_training_edges.py

把 `analyze_error_edges.py` 产出的语义化错误边（F/E/T/L 字符串）转换为 IFSR 训练可用的 feature-index 边。

为什么需要转换？
- 归因阶段的错误边是跨样本稳定的语义 ID（例如 F:layer:pos:feat / E:layer:pos / L:tok_id）。
- 训练阶段（当前实现）EdgePenaltyLoss 在“特征空间”里惩罚 src_feature * dst_feature，因此必须把边落到
  flatten 后的一维 feature index（layer*d_transcoder + feat）。

默认行为（训练可用且推荐）：
- 仅保留 F->F 边；自动丢弃任何包含 E/T/L 的边。
- 兼容两种 F 格式：
  - F:layer:pos:feat  （会忽略 pos）
  - F:layer:feat      （无 pos）

输出格式（train_ifsr.py / edge_penalty_loss.py 期望）：
{
  "error_edges": LongTensor[N,2],
  "edge_weights": FloatTensor[N],
  "meta": {...}
}

示例：
python src/attribution/convert_semantic_edges_to_training_edges.py \
  --input_pt outputs/.../error_edges.pt \
  --output_pt outputs/.../train_error_edges.pt \
  --d_transcoder 16384 \
  --n_layers 26
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path

import torch


@dataclass
class Meta:
    source: str
    kept_edges: int
    dropped_non_feature: int
    d_transcoder: int
    n_layers: int


def _parse_feature_id(fid: str) -> tuple[int, int] | None:
    """返回 (layer, feat)。支持 F:layer:pos:feat 或 F:layer:feat。"""
    if not fid.startswith("F:"):
        return None
    parts = fid.split(":")
    try:
        if len(parts) == 4:
            # F:layer:pos:feat
            layer = int(parts[1])
            feat = int(parts[3])
            return layer, feat
        if len(parts) == 3:
            # F:layer:feat
            layer = int(parts[1])
            feat = int(parts[2])
            return layer, feat
    except Exception:
        return None
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_pt", type=str, required=True, help="analyze_error_edges.py 输出的 error_edges.pt")
    ap.add_argument("--output_pt", type=str, required=True, help="输出的训练用 error_edges.pt")
    ap.add_argument("--d_transcoder", type=int, default=16384)
    ap.add_argument("--n_layers", type=int, default=26)
    args = ap.parse_args()

    in_path = Path(args.input_pt)
    out_path = Path(args.output_pt)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    data = torch.load(in_path, map_location="cpu")

    # 兼容 analyze_error_edges.py 的输出
    edge_ids = data.get("edge_ids", None)
    edge_weights = data.get("edge_weights", None)
    edge_info = data.get("edge_info", None)

    if edge_ids is None or edge_weights is None:
        raise ValueError(
            f"输入文件格式不符合预期：{in_path}。需要包含 edge_ids 和 edge_weights（analyze_error_edges.py 的输出）。"
        )

    # edge_ids: list[tuple[str,str]]
    dropped_non_feature = 0
    out_edges = []
    out_weights = []

    for i, (src, dst) in enumerate(edge_ids):
        src_parsed = _parse_feature_id(src)
        dst_parsed = _parse_feature_id(dst)
        if src_parsed is None or dst_parsed is None:
            dropped_non_feature += 1
            continue

        sl, sf = src_parsed
        dl, df = dst_parsed

        if not (0 <= sl < args.n_layers and 0 <= dl < args.n_layers):
            dropped_non_feature += 1
            continue

        if not (0 <= sf < args.d_transcoder and 0 <= df < args.d_transcoder):
            dropped_non_feature += 1
            continue

        src_idx = sl * args.d_transcoder + sf
        dst_idx = dl * args.d_transcoder + df

        out_edges.append((src_idx, dst_idx))

        # 权重优先使用 edge_weights；若没有则从 edge_info 取 contrast_ratio
        w = None
        if isinstance(edge_weights, torch.Tensor) and i < int(edge_weights.numel()):
            w = float(edge_weights[i].item())
        if w is None and edge_info is not None:
            info = edge_info.get((src, dst))
            if isinstance(info, dict) and "contrast_ratio" in info:
                w = float(info["contrast_ratio"])
        if w is None:
            w = 1.0
        out_weights.append(w)

    edge_tensor = torch.tensor(out_edges, dtype=torch.long)
    weight_tensor = torch.tensor(out_weights, dtype=torch.float)

    meta = Meta(
        source=str(in_path),
        kept_edges=int(edge_tensor.shape[0]),
        dropped_non_feature=int(dropped_non_feature),
        d_transcoder=int(args.d_transcoder),
        n_layers=int(args.n_layers),
    )

    torch.save(
        {
            "error_edges": edge_tensor,
            "edge_weights": weight_tensor,
            "meta": asdict(meta),
        },
        out_path,
    )

    print("=" * 80)
    print("convert_semantic_edges_to_training_edges")
    print("=" * 80)
    print(f"input : {in_path}")
    print(f"output: {out_path}")
    print(f"kept_edges           : {meta.kept_edges}")
    print(f"dropped_non_feature  : {meta.dropped_non_feature}")


if __name__ == "__main__":
    main()
