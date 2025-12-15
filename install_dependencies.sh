#!/bin/bash
# IFSR项目依赖安装脚本

set -e  # 遇到错误立即退出

echo "================================================"
echo "IFSR项目依赖安装脚本"
echo "================================================"
echo ""

# 检查是否在正确的目录
if [ ! -f "requirements.txt" ]; then
    echo "❌ 错误: 请在IFSR-project根目录下运行此脚本"
    exit 1
fi

# 检查conda环境
if [ -z "$CONDA_DEFAULT_ENV" ] || [ "$CONDA_DEFAULT_ENV" == "base" ]; then
    echo "⚠️  警告: 请先创建并激活conda环境"
    echo ""
    echo "示例:"
    echo "  conda create -n ifsr python=3.10"
    echo "  conda activate ifsr"
    echo ""
    exit 1
fi

echo "✅ 当前环境: $CONDA_DEFAULT_ENV"
echo ""

# 设置清华镜像
export PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
export PIP_TRUSTED_HOST=pypi.tuna.tsinghua.edu.cn

# Step 1: 安装Python依赖
echo "📦 步骤 1/4: 安装Python依赖..."
echo "================================================"
echo "使用清华镜像: $PIP_INDEX_URL"
pip install -r requirements.txt
echo ""

# Step 2: 检查circuit-tracer (应该已经包含在项目中)
if [ ! -d "circuit-tracer" ]; then
    echo "❌ 错误: circuit-tracer目录不存在"
    echo "   项目应该已经包含circuit-tracer和TransformerLens"
    echo "   请确保从正确的源下载了完整项目"
    exit 1
else
    echo "✅ 步骤 2/4: circuit-tracer已存在"
    echo ""
fi

# Step 3: 检查TransformerLens (应该已经包含在项目中)
if [ ! -d "circuit-tracer/TransformerLens" ]; then
    echo "❌ 错误: TransformerLens目录不存在"
    echo "   项目应该已经包含TransformerLens"
    echo "   请确保从正确的源下载了完整项目"
    exit 1
else
    echo "✅ 步骤 3/4: TransformerLens已存在"
    echo ""
fi

# Step 4: 安装本地包
echo "🔧 步骤 4/4: 安装本地包..."
echo "================================================"

# 安装circuit-tracer
echo "  → 安装circuit-tracer..."
cd circuit-tracer
pip install -e .
echo ""

# 安装TransformerLens
echo "  → 安装TransformerLens..."
cd TransformerLens
pip install -e .
cd ../..
echo ""

# 安装IFSR
echo "  → 安装IFSR..."
pip install -e .
echo ""

# 安装CLT训练模块
echo "  → 安装sparsify（CLT训练）..."
cd clt-training
pip install -e .
cd ..
echo ""

echo "================================================"
echo "✅ 安装完成！"
echo "================================================"
echo ""
echo "验证安装:"
echo "  python -c 'import circuit_tracer; print(\"circuit-tracer:\", circuit_tracer.__version__)'"
echo "  python -c 'import transformer_lens; print(\"TransformerLens:\", transformer_lens.__version__)'"
echo "  python -c 'import torch; print(\"PyTorch:\", torch.__version__)'"
echo ""
echo "下一步:"
echo "  1. 准备数据: 参考 docs/CLT_GUIDE.md"
echo "  2. 运行示例: python examples/test_local_gemma2_sft_with_clt.py"
echo "  3. 完整流程: 参考 END_TO_END_PIPELINE.md"
echo ""
