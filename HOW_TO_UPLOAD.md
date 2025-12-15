# 如何上传到GitHub

## 第一步：初始化Git仓库

```bash
cd /data/xhl/IFSR-project

# 初始化Git
git init

# 添加所有文件
git add .

# 首次提交
git commit -m "Initial commit: IFSR v0.1.0

- Complete IFSR training method implementation
- CLT integration and loading utilities  
- Batch attribution analysis
- Error edge detection
- MNLI evaluation
- Comprehensive documentation
- Example scripts and configurations
"

# 查看状态
git status
```

## 第二步：创建GitHub仓库

1. 登录GitHub: https://github.com
2. 点击右上角 "+" → "New repository"
3. 填写信息：
   - **Repository name**: `IFSR` 或 `Interpretable-Feature-Space-Regularization`
   - **Description**: `Improving Language Models through Circuit Attribution and Error Edge Penalty`
   - **Public** (建议) 或 Private
   - **不要**勾选 "Initialize this repository with a README"（我们已有）
4. 点击 "Create repository"

## 第三步：推送到GitHub

```bash
# 添加远程仓库（替换YOUR_USERNAME）
git remote add origin https://github.com/YOUR_USERNAME/IFSR.git

# 查看远程仓库
git remote -v

# 推送到main分支
git branch -M main
git push -u origin main
```

## 第四步：创建Release

```bash
# 创建标签
git tag -a v0.1.0 -m "IFSR v0.1.0: Initial Release

Achievements:
- 90.43% accuracy on MNLI (+13.81% over baseline)
- Stable training with edge penalty
- Complete pipeline from CLT to IFSR
"

# 推送标签
git push origin v0.1.0
```

在GitHub网页上：
1. 进入你的仓库
2. 点击 "Releases" → "Create a new release"
3. 选择标签 `v0.1.0`
4. 填写Release notes（可以复制CHANGELOG.md内容）
5. 点击 "Publish release"

## 第五步：完善仓库设置

### 1. 添加Topics

在仓库页面：
- 点击 ⚙️ (设置图标)
- 添加topics: `machine-learning`, `interpretability`, `nlp`, `transformers`, `pytorch`

### 2. 设置Description

在仓库页面顶部：
- 点击 "Edit"
- Description: `Improving Language Models through Circuit Attribution and Error Edge Penalty`
- Website: 你的项目主页（如果有）

### 3. 更新README中的链接

将README.md中的所有 `yourusername` 替换为你的GitHub用户名：

```bash
# 在本地替换
sed -i 's/yourusername/YOUR_ACTUAL_USERNAME/g' README.md
sed -i 's/your.email@example.com/your.actual.email@example.com/g' README.md

# 提交更新
git add README.md
git commit -m "docs: Update README with correct username and email"
git push
```

### 4. 添加GitHub Actions（可选）

创建 `.github/workflows/tests.yml`:

```yaml
name: Tests

on: [push, pull_request]

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v3
      - uses: actions/setup-python@v4
        with:
          python-version: '3.10'
      - name: Install dependencies
        run: |
          pip install -r requirements.txt
          pip install -e .
      - name: Run tests
        run: pytest tests/
```

## 第六步：宣传你的项目

### 1. 写一个推特/X帖子

```
🚀 发布了IFSR (Interpretable Feature-Space Regularization)！

通过CLT归因分析和错误边惩罚，在MNLI上达到90.43%准确率（+13.81%提升）

✅ 可解释的特征空间
✅ 自动错误检测
✅ 端到端训练流程

GitHub: https://github.com/YOUR_USERNAME/IFSR
Paper: [即将发布]

#MachineLearning #AI #NLP #Interpretability
```

### 2. 提交到相关社区

- Reddit: r/MachineLearning
- Hacker News
- Papers With Code (如果有论文)
- Hugging Face Spaces (可以做个Demo)

### 3. 写一篇博客文章

标题建议：
- "IFSR: Making Language Models More Interpretable and Accurate"
- "How We Achieved 90% Accuracy on MNLI with Interpretable AI"
- "Circuit Attribution for LLMs: From Theory to Practice"

## 常见问题

### Q: 文件太大无法上传？

A: GitHub单文件限制100MB。大文件（模型、数据）应该：
1. 添加到 `.gitignore`
2. 使用Git LFS (Large File Storage)
3. 提供下载链接（Google Drive, Hugging Face）

```bash
# 示例：从Git历史中移除大文件
git rm --cached path/to/large/file
git commit -m "Remove large file"
```

### Q: 需要隐藏某些信息？

A: 确保以下信息不要提交：
- API密钥、tokens
- 绝对路径（改为相对路径）
- 个人邮箱（如果不想公开）
- 服务器地址

### Q: 如何处理敏感数据？

A: 
1. 不要提交原始数据
2. 提供数据下载链接或生成脚本
3. 使用小样本数据作为示例

## 检查清单

上传前最后检查：

- [ ] 所有路径都是相对路径或可配置的
- [ ] README中的用户名/邮箱已更新
- [ ] 没有敏感信息（密钥、密码等）
- [ ] 大文件已添加到 `.gitignore`
- [ ] LICENSE文件存在且正确
- [ ] 所有文档链接可用
- [ ] 脚本可以在干净环境中运行
- [ ] requirements.txt完整且版本正确

## 完成！

恭喜！你的IFSR项目现在已经在GitHub上了！🎉

记得定期：
- 回复Issues和PR
- 更新CHANGELOG
- 添加新功能
- 改进文档

祝你的项目获得很多⭐！
