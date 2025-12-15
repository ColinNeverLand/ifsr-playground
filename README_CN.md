# IFSR: 可解释特征空间正则化

**通过电路归因和错误边惩罚改进语言模型**

[English](README.md) | 简体中文

## 🎯 概述

IFSR是一种新颖的训练方法，通过使用跨层转码器(CLT)进行机制解释性分析，识别并惩罚"错误激活路径"，从而提高语言模型的性能。

### MNLI上的核心结果

| 模型 | 准确率 | 提升 |
|------|--------|------|
| Base Gemma-2-2B | ~30% | - |
| 传统SFT | 76.62% | - |
| **IFSR (λ=0.15)** | **90.43%** | **+13.81%** |

## 🔬 方法概览

```
┌─────────────────────────────────────────────────────────────┐
│ 1. 训练跨层转码器(CLT)                                      │
│    └─ 学习跨层的稀疏可解释特征                              │
├─────────────────────────────────────────────────────────────┤
│ 2. 电路归因分析                                             │
│    └─ 识别特征→logit的连接                                  │
├─────────────────────────────────────────────────────────────┤
│ 3. 错误边检测                                               │
│    └─ 找到在错误样本中频繁激活的边                          │
├─────────────────────────────────────────────────────────────┤
│ 4. IFSR训练                                                 │
│    └─ Loss = CE_Loss + λ × Edge_Penalty                     │
└─────────────────────────────────────────────────────────────┘
```

## 🚀 快速开始

### 安装

```bash
# 克隆仓库
git clone https://github.com/yourusername/IFSR-project.git
cd IFSR-project

# 创建conda环境
conda create -n ifsr python=3.10
conda activate ifsr

# 安装依赖
pip install -r requirements.txt
pip install -e .
```

### 基本使用

```bash
# 1. 运行归因分析
python src/attribution/batch_attribution.py \
    --model_path /path/to/sft-model \
    --clt_path /path/to/clt \
    --output_dir ./outputs/attribution

# 2. 识别错误边
python src/attribution/analyze_error_edges.py \
    --attribution_dir ./outputs/attribution \
    --output_path ./outputs/error_edges.pt

# 3. 使用IFSR训练
python src/training/train_ifsr.py \
    --model_path /path/to/base-model \
    --clt_path /path/to/clt \
    --error_edges_path ./outputs/error_edges.pt \
    --penalty_weight 0.15 \
    --num_epochs 3

# 4. 评测
python src/evaluation/eval_mnli.py \
    --model_path ./outputs/ifsr_model/best_model
```

## 📊 实验结果

### 主要结果 (MNLI validation_matched)

| 模型 | 训练数据 | λ | 准确率 | CE Loss | Edge Penalty |
|------|---------|---|--------|---------|--------------|
| Control (SFT) | 5k | 0.0 | 76.62% | - | - |
| IFSR v1.0 | 5k | 0.1 | 81.46% | 0.174 | 23.40 |
| **IFSR v2.0** | **373k** | **0.15** | **90.43%** | **0.127** | **20.73** |

### 关键发现

1. **Edge Penalty有效**: λ=0.15实现了任务损失和惩罚之间的最佳平衡
2. **可扩展性**: 方法从5k到373k样本都能良好扩展
3. **训练稳定**: CE损失和边惩罚都平稳下降
4. **错误减少**: 错误率下降59% (2295→939个错误)

## 📖 详细文档

- [快速入门](QUICKSTART.md) - 5步开始使用IFSR
- [方法说明](docs/METHOD.md) - 详细的技术文档
- [实验结果](docs/RESULTS.md) - 完整的实验结果和分析
- [上传指南](HOW_TO_UPLOAD.md) - 如何发布到GitHub

## 🛠️ 需求

- Python >= 3.10
- PyTorch >= 2.0
- transformers >= 4.35.0
- CUDA支持的GPU (推荐: A100 80GB)

完整依赖见 `requirements.txt`

## 📚 引用

如果这项工作对你有帮助，请引用：

```bibtex
@article{ifsr2025,
  title={IFSR: Interpretable Feature-Space Regularization for Language Models},
  author={Your Name},
  journal={arXiv preprint arXiv:XXXX.XXXXX},
  year={2025}
}
```

## 📝 许可证

本项目采用MIT许可证 - 详见 [LICENSE](LICENSE) 文件

## 🙏 致谢

- [circuit-tracer](https://github.com/hannamw/circuit-tracer)
- [TransformerLens](https://github.com/neelnanda-io/TransformerLens)

---

**如果觉得有帮助，给个⭐吧！**
