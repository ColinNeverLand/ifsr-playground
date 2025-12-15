# IFSR安装指南

完整的环境配置指南，从零开始到可以运行IFSR。

## 🎯 快速安装（推荐）

使用我们提供的自动安装脚本：

```bash
# 1. 创建conda环境
conda create -n ifsr python=3.10
conda activate ifsr

# 2. 运行安装脚本
bash install_dependencies.sh
```

**预计时间**: 10-15分钟（取决于网络速度）

---

## 📋 系统要求

### 硬件要求

| 组件 | 最低配置 | 推荐配置 |
|------|---------|---------|
| GPU | NVIDIA GPU with 24GB+ VRAM | A100 80GB |
| CPU | 8核 | 16核+ |
| 内存 | 32GB | 64GB+ |
| 磁盘 | 100GB | 200GB+ |

### 软件要求

- Linux操作系统（推荐Ubuntu 20.04+）
- CUDA 11.8+ / 12.0+
- Python 3.10+
- Git
- Conda / Miniconda

---

## 🔧 手动安装（详细步骤）

如果自动脚本失败，可以按照以下步骤手动安装。

### Step 1: 创建环境

```bash
# 创建新的conda环境
conda create -n ifsr python=3.10 -y

# 激活环境
conda activate ifsr

# 验证Python版本
python --version  # 应该显示 Python 3.10.x
```

### Step 2: 安装PyTorch和基础依赖

```bash
# 使用清华镜像加速（中国用户）
pip install -i https://pypi.tuna.tsinghua.edu.cn/simple \
    torch>=2.0.0 \
    transformers>=4.35.0 \
    datasets>=2.14.0 \
    accelerate>=0.24.0 \
    safetensors>=0.4.0

# 或使用官方源（国际用户）
pip install torch>=2.0.0 transformers>=4.35.0 datasets>=2.14.0 accelerate>=0.24.0 safetensors>=0.4.0
```

### Step 3: 安装额外依赖

```bash
pip install -i https://pypi.tuna.tsinghua.edu.cn/simple \
    bitsandbytes>=0.41.0 \
    deepspeed>=0.11.0 \
    peft>=0.6.0 \
    numpy>=1.24.0 \
    pandas>=2.0.0 \
    tqdm>=4.65.0 \
    scikit-learn>=1.3.0 \
    scipy>=1.11.0 \
    matplotlib>=3.7.0 \
    seaborn>=0.12.0 \
    pyyaml>=6.0 \
    jsonlines>=3.1.0
```

或者直接使用requirements.txt：

```bash
pip install -i https://pypi.tuna.tsinghua.edu.cn/simple -r requirements.txt
```

### Step 4: 安装circuit-tracer

`circuit-tracer`是用于电路分析和归因的核心依赖。

```bash
# 方法1: 从GitHub克隆（推荐）
git clone https://github.com/hannamw/circuit-tracer.git
cd circuit-tracer
pip install -e .
cd ..

# 方法2: 如果已经有本地副本
# 确保circuit-tracer目录在IFSR-project下，然后：
cd circuit-tracer && pip install -e . && cd ..
```

### Step 5: 安装TransformerLens

`TransformerLens`用于机械可解释性分析。

```bash
# 克隆到circuit-tracer目录下
cd circuit-tracer
git clone https://github.com/neelnanda-io/TransformerLens.git
cd TransformerLens
pip install -e .
cd ../..
```

### Step 6: 安装IFSR主包

```bash
# 在IFSR-project根目录下
pip install -e .
```

### Step 7: 安装CLT训练模块

```bash
# 安装sparsify框架
cd clt-training
pip install -e .
cd ..
```

---

## ✅ 验证安装

运行以下命令验证所有组件是否正确安装：

```bash
# 1. 验证Python包
python << EOF
import torch
print(f"✅ PyTorch: {torch.__version__}")
print(f"✅ CUDA available: {torch.cuda.is_available()}")
print(f"✅ CUDA version: {torch.version.cuda}")

import transformers
print(f"✅ Transformers: {transformers.__version__}")

import circuit_tracer
print(f"✅ circuit-tracer installed")

import transformer_lens
print(f"✅ TransformerLens installed")

print("\n🎉 所有依赖安装成功！")
EOF

# 2. 运行示例测试（如果有模型）
# python examples/test_local_gemma2_sft_with_clt.py
```

**预期输出**：
```
✅ PyTorch: 2.0.0+cu118
✅ CUDA available: True
✅ CUDA version: 11.8
✅ Transformers: 4.35.0
✅ circuit-tracer installed
✅ TransformerLens installed

🎉 所有依赖安装成功！
```

---

## 🐛 常见问题

### Q1: CUDA不可用

**症状**: `torch.cuda.is_available()` 返回 `False`

**解决**:
```bash
# 检查NVIDIA驱动
nvidia-smi

# 重新安装PyTorch（匹配CUDA版本）
# CUDA 11.8
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# CUDA 12.1
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

### Q2: circuit-tracer导入失败

**症状**: `ModuleNotFoundError: No module named 'circuit_tracer'`

**解决**:
```bash
# 确保在正确的环境中
conda activate ifsr

# 重新安装circuit-tracer
cd circuit-tracer
pip install -e .
cd ..

# 验证
python -c "import circuit_tracer; print('OK')"
```

### Q3: TransformerLens导入失败

**症状**: `ModuleNotFoundError: No module named 'transformer_lens'`

**解决**:
```bash
# 检查TransformerLens是否在正确位置
ls circuit-tracer/TransformerLens

# 如果不存在，克隆它
cd circuit-tracer
git clone https://github.com/neelnanda-io/TransformerLens.git
cd TransformerLens
pip install -e .
cd ../..
```

### Q4: deepspeed安装失败

**症状**: `ERROR: Failed building wheel for deepspeed`

**解决**:
```bash
# 安装编译依赖
sudo apt-get update
sudo apt-get install -y build-essential

# 或跳过deepspeed（如果不使用分布式训练）
# 从requirements.txt中移除deepspeed行再安装
```

### Q5: bitsandbytes CUDA版本不匹配

**症状**: `CUDA Setup failed despite GPU being available`

**解决**:
```bash
# 检查CUDA版本
nvcc --version

# 安装匹配的bitsandbytes
pip uninstall bitsandbytes
pip install bitsandbytes==0.41.0  # 或更新版本
```

### Q6: 网络连接问题（pip很慢）

**解决** (中国用户):
```bash
# 使用清华镜像
pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple

# 或一次性使用
pip install -i https://pypi.tuna.tsinghua.edu.cn/simple package_name
```

### Q7: Git clone很慢

**解决** (中国用户):
```bash
# 使用gitee镜像（如果有的话）
# 或使用代理
git config --global http.proxy http://proxy.example.com:port

# 或下载压缩包
wget https://github.com/hannamw/circuit-tracer/archive/refs/heads/main.zip
unzip main.zip
mv circuit-tracer-main circuit-tracer
```

---

## 📁 安装后的目录结构

```
IFSR-project/
├── circuit-tracer/              # ← 新克隆的
│   ├── TransformerLens/         # ← 新克隆的
│   │   └── transformer_lens/
│   └── circuit_tracer/
├── clt-training/
│   └── sparsify/
├── src/
├── scripts/
├── configs/
├── requirements.txt
└── install_dependencies.sh
```

---

## 🚀 下一步

安装完成后，请参考：

1. **快速入门**: `QUICKSTART.md`
2. **完整流程**: `END_TO_END_PIPELINE.md`
3. **CLT训练**: `docs/CLT_GUIDE.md`
4. **方法说明**: `docs/METHOD.md`

---

## 💡 提示

### 使用国内镜像（中国用户）

创建 `~/.pip/pip.conf`:
```ini
[global]
index-url = https://pypi.tuna.tsinghua.edu.cn/simple
[install]
trusted-host = pypi.tuna.tsinghua.edu.cn
```

### 使用Jupyter Notebook

```bash
pip install jupyter ipykernel
python -m ipykernel install --user --name ifsr --display-name "Python (ifsr)"

# 启动Jupyter
jupyter notebook
```

### 使用VS Code

```bash
# 安装VS Code Python扩展
# 选择ifsr conda环境作为Python解释器
```

---

## 📞 获取帮助

如果遇到问题：

1. 查看 `常见问题` 部分
2. 检查GitHub Issues
3. 提交新的Issue并附上详细错误信息

**提交Issue时请包含**：
- 操作系统和版本
- Python版本 (`python --version`)
- PyTorch版本 (`pip show torch`)
- CUDA版本 (`nvcc --version` 和 `nvidia-smi`)
- 完整错误信息和堆栈追踪

---

**祝您使用愉快！🎉**
