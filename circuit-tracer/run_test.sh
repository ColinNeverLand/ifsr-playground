#!/usr/bin/env bash
set -e

echo "激活 IFSR 环境..."
source /data/xhl/miniconda3/bin/activate IFSR

echo "切换到 circuit-tracer 目录..."
cd /data/xhl/circuit-tracer

echo "安装本地 TransformerLens (如果尚未安装)..."
pip install -e TransformerLens --quiet

echo ""
echo "========================================"
echo "开始运行测试..."
echo "========================================"
echo ""

python test_local_gemma2_sft_with_clt.py
