# 公式显示测试

## 块公式测试

总损失函数：

$$
\mathcal{L}_{total} = \mathcal{L}_{task} + \lambda \cdot \mathcal{L}_{ifsr}
$$

错误边集合：

$$
E_{bad} = \{ e \mid f_{err}(e) \ge \tau_{err} \wedge f_{cor}(e) \le \tau_{cor} \wedge count(e) \ge m \}
$$

边激活：

$$
\alpha_{ij} = z_i \cdot z_j
$$

边罚项：

$$
\mathcal{L}_{ifsr} = \mathbb{E}[\sum_{(i,j)\in E_{bad}} w_{ij}\, \phi(\alpha_{ij})]
$$

## 行内公式测试

其中 $\mathcal{L}_{task}$ 可为交叉熵损失或 RL 策略损失，$\mathcal{L}_{ifsr}$ 为错误结构罚项，$\lambda$ 为权重。

特征向量 $z\in\mathbb{R}^{d}$，错误边 $(i,j)\in E_{bad}$。

权重 $w_{ij}$，函数 $\phi(\cdot)$ 可为 $\max(0,\cdot)$、$|\cdot|$ 或 $(\cdot)^2$。

---

✅ 如果以上公式在 Typora 中正常显示，说明格式正确！


