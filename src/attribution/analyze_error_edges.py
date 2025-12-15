#!/usr/bin/env python
"""
分析错误样本和正确样本的激活边差异
找到导致错误推理的关键路径

算法:
1. 统计错误样本中普遍激活的边（出现频率 > threshold）
2. 去除正确样本中普遍激活的边（过滤共同激活的边）
3. 剩下的边就是错误激活路径
"""

import torch
import json
import argparse
import numpy as np
from pathlib import Path
from collections import defaultdict, Counter
from tqdm import tqdm


def load_attribution_graphs(graphs_path):
    """加载归因图"""
    data = torch.load(graphs_path)
    return data['correct_graphs'], data['incorrect_graphs']


def _infer_n_pos(graph_result) -> int:
    """
    从 active_features 推断 token 数（position 维度）。
    active_features: [n_active, 3] = (layer, pos, feat_idx)
    """
    af = graph_result.get("active_features", None)
    if af is None or not isinstance(af, torch.Tensor) or af.numel() == 0:
        # 兜底：无法推断时返回 1，保证不崩
        return 1
    return int(af[:, 1].max().item()) + 1


def _node_id(
    graph_result,
    node_idx: int,
    n_layers: int,
    n_pos: int,
    n_feature_nodes: int,
    *,
    drop_pos: bool = False,
):
    """
    将图中的 node_idx 转成跨样本可比较的“语义 ID”（字符串）。

    重要：Graph 的 adjacency_matrix 行=target, 列=source。
    这里 node_idx 只是节点编号，不稳定；必须映射成语义 ID 才能跨样本统计。
    """
    selected = graph_result.get("selected_features", None)
    active_features = graph_result.get("active_features", None)

    # 1) feature nodes
    if node_idx < n_feature_nodes and selected is not None and active_features is not None:
        feat_row = int(selected[node_idx].item())  # index into active_features
        layer = int(active_features[feat_row, 0].item())
        pos = int(active_features[feat_row, 1].item())
        feat = int(active_features[feat_row, 2].item())
        if drop_pos:
            return f"F:{layer}:{feat}"
        return f"F:{layer}:{pos}:{feat}"

    # 2) error nodes: n_layers * n_pos
    err_start = n_feature_nodes
    err_end = err_start + n_layers * n_pos
    if err_start <= node_idx < err_end:
        rel = node_idx - err_start
        layer = rel // n_pos
        pos = rel % n_pos
        if drop_pos:
            return f"E:{layer}"
        return f"E:{layer}:{pos}"

    # 3) token nodes: n_pos
    tok_start = err_end
    tok_end = tok_start + n_pos
    if tok_start <= node_idx < tok_end:
        pos = node_idx - tok_start
        if drop_pos:
            return "T"
        return f"T:{pos}"

    # 4) logit nodes
    logit_tokens = graph_result.get("logit_tokens", None)
    if isinstance(logit_tokens, torch.Tensor):
        k = node_idx - tok_end
        if 0 <= k < int(logit_tokens.numel()):
            tok_id = int(logit_tokens[k].item())
            return f"L:{tok_id}"

    # fallback
    return f"U:{node_idx}"


def _parse_feature_layer(node_id: str) -> int | None:
    # F:layer:pos:feat 或 F:layer:feat
    if not node_id.startswith("F:"):
        return None
    try:
        return int(node_id.split(":")[1])
    except Exception:
        return None


def extract_edge_keys_from_graph(
    graph_result,
    *,
    n_layers: int,
    layer_range: tuple[int, int] | None = None,
    drop_non_feature_edges: bool = False,
    drop_pos: bool = False,
    drop_logit_edges: bool = False,
    drop_error_edges: bool = False,
    drop_token_edges: bool = False,
):
    """
    从单个图中提取“可跨样本统计”的边 key 集合。
    key 是 (src_id, dst_id) 的二元组字符串。

    - 默认不丢弃 error/token/logit 相关边（满足你的需求）
    - 如果 layer_range 提供，则只约束 feature 节点落在该层范围内
    """
    adj = graph_result["adjacency_matrix"]
    selected = graph_result.get("selected_features", None)
    n_feature_nodes = int(selected.numel()) if isinstance(selected, torch.Tensor) else 0
    n_pos = _infer_n_pos(graph_result)

    nz = torch.nonzero(adj, as_tuple=False)
    out = set()

    layer_min, layer_max = layer_range if layer_range is not None else (None, None)

    for row_col in nz:
        row = int(row_col[0].item())  # target
        col = int(row_col[1].item())  # source

        src_id = _node_id(
            graph_result,
            col,
            n_layers=n_layers,
            n_pos=n_pos,
            n_feature_nodes=n_feature_nodes,
            drop_pos=drop_pos,
        )
        dst_id = _node_id(
            graph_result,
            row,
            n_layers=n_layers,
            n_pos=n_pos,
            n_feature_nodes=n_feature_nodes,
            drop_pos=drop_pos,
        )

        # 过滤指定类型的边：只要 src/dst 含该类型就丢弃
        if drop_logit_edges and (src_id.startswith("L:") or dst_id.startswith("L:")):
            continue
        if drop_error_edges and (src_id.startswith("E:") or dst_id.startswith("E:")):
            continue
        if drop_token_edges and (src_id.startswith("T") or dst_id.startswith("T")):
            # drop_pos 后 token id 为 "T"，未 drop_pos 时为 "T:pos"
            continue

        # 仅当涉及 feature 节点时才应用 layer_range
        if layer_range is not None:
            for nid in (src_id, dst_id):
                lyr = _parse_feature_layer(nid)
                if lyr is None:
                    continue
                if not (layer_min <= lyr <= layer_max):
                    src_id = None
                    break
            if src_id is None:
                continue

        if drop_non_feature_edges:
            if not (src_id.startswith("F:") and dst_id.startswith("F:")):
                continue

        out.add((src_id, dst_id))

    return out


def extract_edges_from_graph(
    graph_result,
    layer_range: tuple[int, int] | None = None,
    only_feature_edges: bool = True,
):
    """
    从归因图中提取所有非零边
    返回: set of (src_idx, dst_idx, weight) tuples
    """
    adj = graph_result["adjacency_matrix"]
    n_nodes = adj.shape[0]

    # 默认：全部节点都允许
    keep_node = torch.ones(n_nodes, dtype=torch.bool)

    # 如果有 selected_features，则可以精确区分“特征节点”和其它节点
    selected = graph_result.get("selected_features", None)
    active_features = graph_result.get("active_features", None)
    if selected is not None:
        # selected: [n_feature_nodes]，索引到 active_features
        if isinstance(selected, torch.Tensor):
            selected = selected.squeeze()
        n_feature_nodes = int(selected.shape[0])

        # 先假定只有前 n_feature_nodes 是特征节点
        feature_mask = torch.zeros(n_nodes, dtype=torch.bool)
        feature_mask[:n_feature_nodes] = True

        # 如果只保留特征节点相关的边，非特征节点标记为 False
        if only_feature_edges:
            keep_node &= feature_mask

        # 如果指定了层范围，则进一步根据层号过滤特征节点
        if layer_range is not None and active_features is not None:
            layer_min, layer_max = layer_range
            # active_features: [n_active_features, 3] -> (layer, pos, feat_idx)
            layers = active_features[:, 0].long()

            layer_keep = torch.zeros_like(feature_mask)
            for node_idx in range(n_feature_nodes):
                feat_idx = int(selected[node_idx])
                layer = int(layers[feat_idx].item())
                if layer_min <= layer <= layer_max:
                    layer_keep[node_idx] = True

            # 只保留指定层的特征节点
            keep_node &= layer_keep
    else:
        # 兼容旧结果：没有 selected_features 时无法做精确映射
        # 这里只能根据 only_feature_edges 决定是否退化为“全部节点”或“保持旧行为”
        if only_feature_edges:
            print(
                "⚠️  当前归因结果中没有 selected_features 字段，"
                "无法精确识别特征节点；暂时退化为使用全部节点。"
            )
    
    # 找到所有非零边
    nonzero_indices = torch.nonzero(adj, as_tuple=False)
    edges = set()
    
    for idx in nonzero_indices:
        src, dst = idx[0].item(), idx[1].item()
        # 只保留落在允许节点集合中的边
        if not (keep_node[src] and keep_node[dst]):
            continue
        weight = adj[src, dst].item()
        edges.add((src, dst, weight))
    
    return edges


def extract_edge_patterns(
    graphs,
    normalize_by_graph_size: bool = False,
    layer_range: tuple[int, int] | None = None,
    only_feature_edges: bool = True,
):
    """
    从多个图中提取边的模式
    返回: {(src, dst): count} 字典
    """
    edge_counter = Counter()
    
    for graph in tqdm(graphs, desc="Extracting edges"):
        edges = extract_edges_from_graph(
            graph,
            layer_range=layer_range,
            only_feature_edges=only_feature_edges,
        )
        
        # 只记录边的存在，不考虑权重
        for src, dst, _ in edges:
            edge_counter[(src, dst)] += 1
    
    return edge_counter


def compute_edge_frequency(edge_counter, n_graphs):
    """计算边的频率"""
    edge_freq = {}
    for edge, count in edge_counter.items():
        edge_freq[edge] = count / n_graphs
    return edge_freq


def find_error_edges(
    correct_graphs,
    incorrect_graphs,
    error_threshold: float = 0.3,
    correct_threshold: float = 0.1,
    min_count: int = 2,
    layer_range: tuple[int, int] | None = None,
    only_feature_edges: bool = True,
    drop_pos: bool = False,
    drop_logit_edges: bool = False,
    drop_error_edges: bool = False,
    drop_token_edges: bool = False,
):
    """
    找到错误激活路径
    
    Args:
        correct_graphs: 正确样本的归因图
        incorrect_graphs: 错误样本的归因图
        error_threshold: 错误样本中边出现的最低频率
        correct_threshold: 正确样本中边出现的最高频率（超过则过滤）
        min_count: 边至少出现的绝对次数
    
    Returns:
        error_edges: {(src, dst): {'error_freq', 'correct_freq', 'count'}}
    """
    print("\n" + "="*80)
    print("分析错误激活边")
    print("="*80)
    
    print(f"\n参数设置:")
    print(f"  - 错误样本数: {len(incorrect_graphs)}")
    print(f"  - 正确样本数: {len(correct_graphs)}")
    print(f"  - 错误样本频率阈值: {error_threshold}")
    print(f"  - 正确样本频率阈值: {correct_threshold}")
    print(f"  - 最小出现次数: {min_count}")
    print(f"  - drop_pos: {drop_pos}")
    print(f"  - drop_logit_edges: {drop_logit_edges}")
    print(f"  - drop_error_edges: {drop_error_edges}")
    print(f"  - drop_token_edges: {drop_token_edges}")
    
    # 说明：跨样本统计时不能用 (src_idx,dst_idx) 这种“节点编号”。
    # 因为每个图的 selected_features 不同，节点 0 在不同样本里代表不同 feature。
    # 因此这里改用语义化 ID（F/E/T/L）进行统计。

    n_layers = 26  # Gemma2-2B 固定 26 层；如未来换模型可再参数化
    
    # Step 1: 在错误样本中统计边（只统计错误样本出现过的边，避免遍历全部正确样本边空间）
    print(f"\n[1/3] 统计错误样本中的边（语义化 edge id）...")
    error_edge_counter = Counter()
    for g in tqdm(incorrect_graphs, desc="Extracting incorrect edges"):
        keys = extract_edge_keys_from_graph(
            g,
            n_layers=n_layers,
            layer_range=layer_range,
            drop_non_feature_edges=False if not only_feature_edges else True,
            drop_pos=drop_pos,
            drop_logit_edges=drop_logit_edges,
            drop_error_edges=drop_error_edges,
            drop_token_edges=drop_token_edges,
        )
        for k in keys:
            error_edge_counter[k] += 1

    n_incorrect = max(len(incorrect_graphs), 1)
    # 频率只用于展示；筛选使用 required_min_count（见下）
    error_edge_freq = compute_edge_frequency(error_edge_counter, n_incorrect)
    
    print(f"  - 错误样本中总边数: {len(error_edge_counter)}")
    print(f"  - 频率 > {error_threshold} 的边数: {sum(1 for f in error_edge_freq.values() if f > error_threshold)}")
    
    # 动态调整绝对出现次数阈值：
    # - 错误样本很少时（例如 1-3 个），单次出现会导致 error_freq 很高（0.33/0.5/1.0）
    # - 用 required_min_count 强制边在多个错误样本中重复出现，避免“几乎全保留”
    required_min_count = max(min_count, int(np.ceil(error_threshold * n_incorrect)))

    # 先筛出候选边：必须在错误样本中出现次数 >= required_min_count
    candidates = {e for e, c in error_edge_counter.items() if c >= required_min_count}

    # Step 2: 只对候选边统计正确样本出现次数（显著省内存/时间）
    print(f"\n[2/3] 统计正确样本中的边（仅对候选边）...")
    correct_edge_counter = Counter()
    for g in tqdm(correct_graphs, desc="Scanning correct graphs"):
        keys = extract_edge_keys_from_graph(
            g,
            n_layers=n_layers,
            layer_range=layer_range,
            drop_non_feature_edges=False if not only_feature_edges else True,
            drop_pos=drop_pos,
            drop_logit_edges=drop_logit_edges,
            drop_error_edges=drop_error_edges,
            drop_token_edges=drop_token_edges,
        )
        for k in keys.intersection(candidates):
            correct_edge_counter[k] += 1

    n_correct = max(len(correct_graphs), 1)
    correct_edge_freq = compute_edge_frequency(correct_edge_counter, n_correct)
    
    print(f"  - 正确样本中总边数: {len(correct_edge_counter)}")
    print(f"  - 频率 > {correct_threshold} 的边数: {sum(1 for f in correct_edge_freq.values() if f > correct_threshold)}")
    
    # Step 3: 找到错误激活边
    print(f"\n[3/3] 识别错误激活边...")
    error_edges = {}
    
    for edge in candidates:
        ef = error_edge_counter[edge] / n_incorrect
        cf = correct_edge_counter.get(edge, 0) / n_correct

        if ef < error_threshold:
            continue
        if cf > correct_threshold:
            continue
        
        src_id, dst_id = edge
        error_edges[edge] = {
            "src": src_id,
            "dst": dst_id,
            "edge_type": f"{src_id.split(':')[0]}->{dst_id.split(':')[0]}",
            "error_freq": ef,
            "correct_freq": cf,
            "error_count": int(error_edge_counter[edge]),
            "correct_count": int(correct_edge_counter.get(edge, 0)),
            "contrast_ratio": ef / max(cf, 1e-6),
        }
    
    print(f"\n✓ 找到 {len(error_edges)} 条错误激活边")
    
    # 按对比度排序
    sorted_error_edges = sorted(
        error_edges.items(),
        key=lambda x: x[1]['contrast_ratio'],
        reverse=True
    )
    
    return dict(sorted_error_edges), error_edge_freq, correct_edge_freq


def analyze_edge_statistics(error_edges):
    """分析错误边的统计特性"""
    print("\n" + "="*80)
    print("错误边统计")
    print("="*80)
    
    if not error_edges:
        print("没有找到错误边")
        return
    
    error_freqs = [info['error_freq'] for info in error_edges.values()]
    correct_freqs = [info['correct_freq'] for info in error_edges.values()]
    contrast_ratios = [info['contrast_ratio'] for info in error_edges.values()]
    
    print(f"\n错误样本激活频率:")
    print(f"  - 平均: {np.mean(error_freqs):.4f}")
    print(f"  - 中位数: {np.median(error_freqs):.4f}")
    print(f"  - 标准差: {np.std(error_freqs):.4f}")
    print(f"  - 范围: [{np.min(error_freqs):.4f}, {np.max(error_freqs):.4f}]")
    
    print(f"\n正确样本激活频率:")
    print(f"  - 平均: {np.mean(correct_freqs):.4f}")
    print(f"  - 中位数: {np.median(correct_freqs):.4f}")
    print(f"  - 标准差: {np.std(correct_freqs):.4f}")
    print(f"  - 范围: [{np.min(correct_freqs):.4f}, {np.max(correct_freqs):.4f}]")
    
    print(f"\n对比度 (错误/正确):")
    print(f"  - 平均: {np.mean(contrast_ratios):.2f}x")
    print(f"  - 中位数: {np.median(contrast_ratios):.2f}x")
    print(f"  - 最大: {np.max(contrast_ratios):.2f}x")
    
    # Top-20 错误边
    print(f"\nTop-20 最显著的错误边:")
    sorted_edges = sorted(
        error_edges.items(),
        key=lambda x: x[1]['contrast_ratio'],
        reverse=True
    )
    
    # 使用edge_type字段（如果存在）
    if sorted_edges and 'edge_type' in sorted_edges[0][1]:
        print(f"{'Rank':<6} {'Edge Type':<15} {'Error Freq':<12} {'Correct Freq':<14} {'Contrast':<12} {'Error Count':<12}")
        print("-" * 100)
        for rank, (edge, info) in enumerate(sorted_edges[:20], 1):
            etype = info.get('edge_type', 'N/A')
            print(f"{rank:<6} {etype:<15} {info['error_freq']:<12.4f} {info['correct_freq']:<14.4f} "
                  f"{info['contrast_ratio']:<12.2f}x {info.get('error_count', 0):<12}")
    else:
        print(f"{'Rank':<6} {'Edge':<40} {'Error Freq':<12} {'Correct Freq':<14} {'Contrast':<10}")
        print("-" * 100)
        for rank, (edge, info) in enumerate(sorted_edges[:20], 1):
            src, dst = edge
            src_str = str(src)[:18] if len(str(src)) > 18 else str(src)
            dst_str = str(dst)[:18] if len(str(dst)) > 18 else str(dst)
            print(f"{rank:<6} {src_str}->{dst_str:<20} {info['error_freq']:<12.4f} "
                  f"{info['correct_freq']:<14.4f} {info['contrast_ratio']:<10.2f}x")


def save_results(error_edges, error_freq, correct_freq, output_dir):
    """保存分析结果"""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 保存错误边（JSON 格式）
    error_edges_serializable = {}
    for (src, dst), info in error_edges.items():
        edge_key = f"{src}_{dst}"
        error_edges_serializable[edge_key] = {
            'src': src,
            'dst': dst,
            **info
        }
    
    with open(output_dir / 'error_edges.json', 'w') as f:
        json.dump(error_edges_serializable, f, indent=2)
    
    # 保存为 PyTorch 格式：
    # - edge_ids: 语义化 ID 的列表（可跨样本对齐）
    # - edge_weights: 对比度
    edge_ids = [(k[0], k[1]) for k in error_edges.keys()]
    edge_weights = torch.tensor([info["contrast_ratio"] for info in error_edges.values()])
    torch.save(
        {
            "edge_ids": edge_ids,
            "edge_weights": edge_weights,
            "edge_info": error_edges,
        },
        output_dir / "error_edges.pt",
    )
    
    print(f"\n✓ 结果已保存到: {output_dir}")
    print(f"  - error_edges.json: 人类可读格式")
    print(f"  - error_edges.pt: 训练用格式")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_dir', type=str, required=True,
                        help='归因结果目录 (包含 attribution_graphs.pt)')
    parser.add_argument('--error_threshold', type=float, default=0.3,
                        help='错误样本中边出现的最低频率')
    parser.add_argument('--correct_threshold', type=float, default=0.1,
                        help='正确样本中边出现的最高频率')
    parser.add_argument('--min_count', type=int, default=2,
                        help='边至少出现的绝对次数')
    parser.add_argument('--output_dir', type=str, default=None,
                        help='输出目录（默认为 input_dir/error_analysis）')
    parser.add_argument(
        '--layer_range',
        type=str,
        default=None,
        help="仅考虑指定层范围内的特征边，例如 '18-25'；默认：所有层",
    )
    parser.add_argument(
        '--feature_only',
        action='store_true',
        help='只考虑特征节点之间的边（默认建议开启）',
    )
    parser.add_argument(
        "--n_layers",
        type=int,
        default=26,
        help="模型层数（Gemma2-2B 默认为 26）",
    )
    parser.add_argument(
        "--drop_pos",
        action="store_true",
        help="语义化 ID 去掉 position：F:layer:pos:feat -> F:layer:feat；E:layer:pos -> E:layer；T:pos -> T",
    )
    parser.add_argument(
        "--drop_logit_edges",
        action="store_true",
        help="丢弃任何涉及 logit 节点（L:*）的边",
    )
    parser.add_argument(
        "--drop_error_edges",
        action="store_true",
        help="丢弃任何涉及 error 节点（E:*）的边",
    )
    parser.add_argument(
        "--drop_token_edges",
        action="store_true",
        help="丢弃任何涉及 token 节点（T 或 T:*）的边",
    )
    
    args = parser.parse_args()
    
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir) if args.output_dir else input_dir / 'error_analysis'
    
    # 加载归因图
    print(f"加载归因图: {input_dir / 'attribution_graphs.pt'}")
    correct_graphs, incorrect_graphs = load_attribution_graphs(
        input_dir / 'attribution_graphs.pt'
    )
    
    print(f"✓ 加载完成")
    print(f"  - 正确样本: {len(correct_graphs)}")
    print(f"  - 错误样本: {len(incorrect_graphs)}")
    
    # 解析层范围
    layer_range = None
    if args.layer_range is not None:
        try:
            a, b = args.layer_range.split("-")
            layer_range = (int(a), int(b))
            print(f"\n仅考虑层范围: [{layer_range[0]}, {layer_range[1]}]")
        except Exception:
            print(f"⚠️ 无法解析 layer_range='{args.layer_range}'，将忽略层过滤")
            layer_range = None
    
    # 找到错误边
    error_edges, error_freq, correct_freq = find_error_edges(
        correct_graphs,
        incorrect_graphs,
        error_threshold=args.error_threshold,
        correct_threshold=args.correct_threshold,
        min_count=args.min_count,
        layer_range=layer_range,
        # 默认不丢弃 error/token/logit 相关边；如需只看 feature->feature 可显式 --feature_only
        only_feature_edges=args.feature_only,
        drop_pos=args.drop_pos,
        drop_logit_edges=args.drop_logit_edges,
        drop_error_edges=args.drop_error_edges,
        drop_token_edges=args.drop_token_edges,
    )
    
    # 统计分析
    analyze_edge_statistics(error_edges)
    
    # 保存结果
    save_results(error_edges, error_freq, correct_freq, output_dir)
    
    print("\n" + "="*80)
    print("✓ 错误边分析完成！")
    print("="*80)
    print("\n下一步:")
    print("  1. 检查 error_edges.json 确认错误边是否合理")
    print("  2. 将 error_edges.pt 集成到 CLT 训练中")
    print("  3. 在 loss 中添加罚项惩罚这些错误边")


if __name__ == "__main__":
    main()
