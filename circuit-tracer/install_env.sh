#!/usr/bin/env bash
set -e

echo "=========================================="
echo "安装 circuit-tracer 环境 (使用国内镜像)"
echo "=========================================="

# 激活 IFSR 环境
source /data/xhl/miniconda3/bin/activate IFSR

# 设置 pip 镜像
PIP_INDEX="https://pypi.tuna.tsinghua.edu.cn/simple"

echo ""
echo "Step 1: 安装 circuit-tracer 的依赖（不包括 transformer-lens）"
echo "----------------------------------------"

pip install -i $PIP_INDEX \
    einops>=0.8.0 \
    huggingface_hub>=0.26.0 \
    "ipykernel>=6.29.5,<7.0.0" \
    ipywidgets>=8.1.7 \
    "numpy>=1.24.0" \
    pydantic>=2.0.0 \
    safetensors>=0.5.0 \
    tokenizers>=0.21.0 \
    torch>=2.0.0 \
    tqdm>=4.60.0 \
    transformers>=4.50.0

echo ""
echo "Step 2: 安装本地 TransformerLens 的额外依赖"
echo "----------------------------------------"

pip install -i $PIP_INDEX \
    accelerate>=0.23.0 \
    "beartype>=0.14.1" \
    better-abc \
    datasets>=2.7.1 \
    fancy-einsum \
    jaxtyping>=0.2.11 \
    pandas>=1.1.5 \
    rich>=12.6.0 \
    sentencepiece \
    transformers-stream-generator \
    typeguard \
    typing-extensions \
    wandb>=0.13.5

echo ""
echo "Step 3: 安装本地 TransformerLens"
echo "----------------------------------------"

cd /data/xhl/circuit-tracer/TransformerLens
pip install -e .

echo ""
echo "Step 4: 安装本地 circuit-tracer"
echo "----------------------------------------"

cd /data/xhl/circuit-tracer
pip install -e .

echo ""
echo "=========================================="
echo "✓ 安装完成!"
echo "=========================================="
echo ""
echo "验证安装..."
python -c "import circuit_tracer; print('✓ circuit_tracer import 成功')"
python -c "import transformer_lens; print('✓ transformer_lens import 成功')"
python -c "from circuit_tracer.replacement_model import ReplacementModel; print('✓ ReplacementModel import 成功')"
python -c "from circuit_tracer.transcoder.cross_layer_transcoder import load_clt; print('✓ load_clt import 成功')"

echo ""
echo "全部完成! 现在可以运行测试脚本了:"
echo "  cd /data/xhl/circuit-tracer"
echo "  python test_local_gemma2_sft_with_clt.py"
