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


def extract_edges_from_graph(graph_result):
    """
    从归因图中提取所有非零边
    返回: set of (src_idx, dst_idx, weight) tuples
    """
    adj = graph_result['adjacency_matrix']
    
    # 找到所有非零边
    nonzero_indices = torch.nonzero(adj, as_tuple=False)
    edges = set()
    
    for idx in nonzero_indices:
        src, dst = idx[0].item(), idx[1].item()
        weight = adj[src, dst].item()
        edges.add((src, dst, weight))
    
    return edges


def extract_edge_patterns(graphs, normalize_by_graph_size=False):
    """
    从多个图中提取边的模式
    返回: {(src, dst): count} 字典
    """
    edge_counter = Counter()
    
    for graph in tqdm(graphs, desc="Extracting edges"):
        edges = extract_edges_from_graph(graph)
        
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


def find_error_edges(correct_graphs, incorrect_graphs, 
                     error_threshold=0.3,
                     correct_threshold=0.1,
                     min_count=2):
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
    
    # Step 1: 统计错误样本中的边
    print(f"\n[1/3] 统计错误样本中的边...")
    error_edge_counter = extract_edge_patterns(incorrect_graphs)
    error_edge_freq = compute_edge_frequency(error_edge_counter, len(incorrect_graphs))
    
    print(f"  - 错误样本中总边数: {len(error_edge_counter)}")
    print(f"  - 频率 > {error_threshold} 的边数: {sum(1 for f in error_edge_freq.values() if f > error_threshold)}")
    
    # Step 2: 统计正确样本中的边
    print(f"\n[2/3] 统计正确样本中的边...")
    correct_edge_counter = extract_edge_patterns(correct_graphs)
    correct_edge_freq = compute_edge_frequency(correct_edge_counter, len(correct_graphs))
    
    print(f"  - 正确样本中总边数: {len(correct_edge_counter)}")
    print(f"  - 频率 > {correct_threshold} 的边数: {sum(1 for f in correct_edge_freq.values() if f > correct_threshold)}")
    
    # Step 3: 找到错误激活边
    print(f"\n[3/3] 识别错误激活边...")
    error_edges = {}
    
    for edge, error_freq in error_edge_freq.items():
        # 必须在错误样本中频繁出现
        if error_freq < error_threshold:
            continue
        
        # 必须至少出现 min_count 次
        if error_edge_counter[edge] < min_count:
            continue
        
        # 不能在正确样本中也频繁出现
        correct_freq = correct_edge_freq.get(edge, 0.0)
        if correct_freq > correct_threshold:
            continue
        
        error_edges[edge] = {
            'error_freq': error_freq,
            'correct_freq': correct_freq,
            'error_count': error_edge_counter[edge],
            'correct_count': correct_edge_counter.get(edge, 0),
            'contrast_ratio': error_freq / max(correct_freq, 1e-6),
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
    print(f"{'Rank':<6} {'Edge':<20} {'Error Freq':<12} {'Correct Freq':<14} {'Contrast':<10}")
    print("-" * 80)
    
    sorted_edges = sorted(
        error_edges.items(),
        key=lambda x: x[1]['contrast_ratio'],
        reverse=True
    )
    
    for rank, (edge, info) in enumerate(sorted_edges[:20], 1):
        src, dst = edge
        print(f"{rank:<6} ({src:<4}, {dst:<4}){'':<6} "
              f"{info['error_freq']:<12.4f} "
              f"{info['correct_freq']:<14.4f} "
              f"{info['contrast_ratio']:<10.2f}x")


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
    
    # 保存为训练可用的格式（PyTorch）
    error_edge_list = torch.tensor([[src, dst] for src, dst in error_edges.keys()])
    error_edge_weights = torch.tensor([info['contrast_ratio'] for info in error_edges.values()])
    
    torch.save({
        'error_edges': error_edge_list,  # [N, 2]
        'edge_weights': error_edge_weights,  # [N]
        'edge_info': error_edges,  # 完整信息
    }, output_dir / 'error_edges.pt')
    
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
    
    # 找到错误边
    error_edges, error_freq, correct_freq = find_error_edges(
        correct_graphs,
        incorrect_graphs,
        error_threshold=args.error_threshold,
        correct_threshold=args.correct_threshold,
        min_count=args.min_count,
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
