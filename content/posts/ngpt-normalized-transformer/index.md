---
title: "nTransformer：在超球面上学习的归一化 Transformer"
date: 2026-12-12
draft: false
weight: 2
tags: ["nTransformer", "Normalized Transformer", "Hypersphere", "Representation Learning"]
categories: ["Architecture"]
summary: "从超球面表示学习视角理解 nGPT 的归一化结构、残差更新与训练加速。"
---

## 1. 背景

标准 Transformer 大量依赖 LayerNorm 或 RMSNorm 来稳定训练，同时使用 weight decay 约束参数规模，并通过 learning-rate warmup 避免训练初期的数值不稳定。nGPT（Normalized GPT）提出了另一条路线：不再让向量的长度承担表示能力，而是把 Embedding、隐藏状态以及 Attention/MLP 中的矩阵向量全部约束到单位超球面上，只使用向量方向表达语义。

从几何视角看，输入 token 的隐藏状态始终在超球面表面移动。每个 Transformer 层包含两次位移：Attention 给出一次目标方向，MLP 再给出一次目标方向。网络学习的过程，就是逐层把输入 token 的表示推向能够正确预测下一个 token 的位置。

nGPT 的主要目标可以概括为：

- **统一表示尺度**：所有参与相似度计算的向量均为单位范数，点积可以直接解释为余弦相似度；
- **控制更新方向**：Attention 和 MLP 的输出只提供目标方向，隐藏状态通过可学习的逐维步长向目标移动；
- **改善优化条件**：消除无约束向量范数带来的病态矩阵与不稳定有效学习率；
- **加速收敛**：论文报告在不同上下文长度下，达到相同性能所需的训练 token 数减少约 4-20 倍。

## 2. 超球面上的表示学习

### 2.1 单位范数约束

定义归一化算子

$$
\operatorname{Norm}(x)=\frac{x}{\lVert x\rVert_2}.
$$

nGPT 在每次参数更新后，沿 Embedding 维度对输入/输出 Embedding，以及 Attention 和 MLP 的投影矩阵进行归一化。对于矩阵 $W=[w_1,\ldots,w_m]$，其每一个参与点积的向量都满足

$$
\lVert w_j\rVert_2=1.
$$

因此，当隐藏状态 $h$ 同样满足 $\lVert h\rVert_2=1$ 时，线性投影中的每一个标量都可以写成

$$
w_j^\top h=\cos\theta_j\in[-1,1].
$$

模型不再通过任意放大向量范数改变输出，而是通过调整向量夹角学习表示。由于参数范数被显式固定，nGPT 也不再需要使用 weight decay 间接控制参数大小。

### 2.2 输出 Logits 的缩放

单位范数使输出 Embedding 与隐藏状态之间的点积被限制在 $[-1,1]$，这会限制 softmax 分布的置信度。nGPT 为每个词表维度引入可学习缩放参数 $s_z\in\mathbb{R}^{V}$：

$$
z=E_{\text{output}}h,
\qquad
z\leftarrow z\odot s_z.
$$

这里 $s_z$ 承担温度调节的作用，使“方向相似度”和“预测置信度”解耦。

## 3. nTransformer 的残差更新

### 3.1 从球面插值到残差更新

对于单位超球面上的两个点 $a$ 和 $b$，严格的球面线性插值为

$$
\operatorname{SLERP}(a,b;\alpha)
=\frac{\sin((1-\alpha)\theta)}{\sin\theta}a
+\frac{\sin(\alpha\theta)}{\sin\theta}b,
\qquad
\theta=\arccos(a^\top b).
$$

论文发现可以使用更简单的线性插值近似：

$$
a\leftarrow a+\alpha(b-a),
$$

然后通过 $\operatorname{Norm}(\cdot)$ 将更新后的向量重新投影到单位超球面。

### 3.2 Eigen Learning Rates

nGPT 不使用单一标量控制残差强度，而是为每一个隐藏维度学习独立步长。Attention 和 MLP 的更新分别为

$$
\begin{aligned}
h_A &= \operatorname{Norm}(\operatorname{ATTN}(h)),\\
h &\leftarrow \operatorname{Norm}\left(h+\alpha_A\odot(h_A-h)\right),\\[4pt]
h_M &= \operatorname{Norm}(\operatorname{MLP}(h)),\\
h &\leftarrow \operatorname{Norm}\left(h+\alpha_M\odot(h_M-h)\right),
\end{aligned}
$$

其中 $\alpha_A,\alpha_M\in\mathbb{R}_{\ge 0}^{d_{\text{model}}}$ 是可学习向量，论文称其为 **eigen learning rates**。它们可以理解为对角变量度量矩阵：不同表示维度拥有不同的内部更新速度。归一化操作则对应流形优化中的 retraction，把更新结果重新映射回约束空间。

附录中的参数分析进一步给出了 eigen learning rates 的实际含义。训练完成后，Attention 的平均更新比例约为 $20\%-25\%$，MLP 的平均更新比例约为 $32\%-37\%$。这意味着网络每一层通常只沿模块提出的目标方向移动一小步，而不是完全替换当前隐藏状态。更大的模型具有更多层，因此单层学到的步长通常更小；MLP 的步长普遍大于 Attention，可能说明参数量更大的 MLP 在该设置下能够提供质量更高的目标方向。

与标准 Transformer 相比，这种写法有两个关键变化：

- 残差不再是无约束的 $h+h_A$，而是从当前状态 $h$ 指向目标状态 $h_A$ 的受控位移；
- 每次 Attention/MLP 更新后立即归一化，因此最后一层之后不再需要额外的 RMSNorm。

### 3.3 黎曼优化视角

如果把 $h-h_A$ 看作欧氏空间中的更新方向，更严格的黎曼优化需要先将其投影到超球面的切空间：

$$
g_{\text{proj}}=h_A-h(h^\top h_A).
$$

使用变量度量矩阵 $B_A$ 后，更新可以写成

$$
h\leftarrow\operatorname{Norm}\left(
h-B_A\left(h(h^\top h_A)-h_A\right)
\right).
$$

其中最后的 $\operatorname{Norm}$ 就是 retraction。论文实验发现内积项 $h^\top h_A$ 对结果影响很小，因此主体实验采用前文更简单的 LERP 更新。这个结果也解释了为什么没有必要为每层使用计算成本更高的精确 SLERP。

### 3.4 与 ReZero、NormFormer 的区别

ReZero 同样为残差分支引入可学习系数，但其更新为

$$
h\leftarrow h+\alpha h_T.
$$

这里 $\alpha$ 缩放的是模块输出本身，其含义会受到输出投影矩阵范数影响。nGPT 缩放的则是从当前状态指向归一化目标的方向：

$$
h\leftarrow\operatorname{Norm}\left(
h+\alpha_T(\operatorname{Norm}(h_T)-h)
\right).
$$

因此 nGPT 的 $\alpha_T$ 才能直接解释为模块对隐藏状态的贡献比例，并且对输出投影矩阵的整体缩放不敏感。NormFormer 虽然加入了额外归一化与缩放，但没有约束隐藏状态和网络参数始终处于单位超球面，因此也不具备相同的几何解释。

## 4. Attention 与 MLP 的归一化

### 4.1 Self-Attention

标准 Attention 首先计算

$$
q=hW_q,\qquad k=hW_k,\qquad v=hW_v.
$$

nGPT 沿 Embedding 维度归一化 $W_q,W_k,W_v,W_o$，并在注入 RoPE 后再次归一化 $q$ 和 $k$：

$$
q\leftarrow \operatorname{Norm}(q)\odot s_{qk},
\qquad
k\leftarrow \operatorname{Norm}(k)\odot s_{qk},
$$

其中 $s_{qk}\in\mathbb{R}^{d_k}$ 是可学习缩放向量。归一化后的 $q$ 与 $k$ 点积方差约为 $1/d_k$，因此论文将标准 Attention 中的 softmax 缩放因子从 $1/\sqrt{d_k}$ 改为 $\sqrt{d_k}$：

$$
\operatorname{Attention}(q,k,v)
=\operatorname{softmax}\left(\sqrt{d_k}\,qk^\top+M\right)v.
$$

这一修改不是简单调大 Attention logits，而是补偿单位向量点积带来的方差变化。

### 4.2 QK Norm 与长度外推

附录 A.8 揭示了 QK Norm 一个容易被训练集指标掩盖的作用：它主要改善长度外推，而不只是分布内性能。论文在 PG19 上将测试长度从 1K 扩展到 32K。标准 GPT 超过预训练长度后 perplexity 快速上升，而 nGPT 在更长序列上仍保持相对稳定。

<img class="article-figure figure-full" src="ngpt-length-extrapolation.png" alt="nGPT 在 PG19 上的长度外推能力以及 QK Norm 消融结果">

移除 QK Norm 后，nGPT 在验证集与常规下游任务上的结果几乎不变，但长上下文外推明显退化。这是因为 $W_q$、$W_k$ 与隐藏状态归一化只能保证单个投影分量受控；多个分量组成每个 head 的 $q$、$k$ 后还会受到 RoPE 影响。QK Norm 会把它们重新拉回 head 维度对应的超球面，从而保证最终点积仍然有界。

### 4.3 MLP

对于使用 SwiGLU 的 MLP，标准计算为

$$
u=hW_u,\qquad \nu=hW_\nu,
\qquad
h_M=\left(u\odot\operatorname{SiLU}(\nu)\right)W_{o,\text{MLP}}.
$$

nGPT 对 $W_u,W_\nu,W_{o,\text{MLP}}$ 进行归一化，并引入可学习缩放：

$$
u\leftarrow u\odot s_u,
\qquad
\nu\leftarrow \nu\odot s_\nu\sqrt{d_{\text{model}}}.
$$

其中 $\sqrt{d_{\text{model}}}$ 用来把 $\nu$ 推入 SiLU 的有效非线性区域。对于随机单位向量，点积绝对值的期望约为

$$
\mathbb{E}[|\cos\theta|]
\approx\frac{0.7979}{\sqrt{d_{\text{model}}}}.
$$

如果不进行放大，$\nu$ 会集中在 0 附近，此时

$$
\operatorname{SiLU}(\nu)\approx\frac{\nu}{2},
$$

门控函数接近线性。乘以 $\sqrt{d_{\text{model}}}$ 可以恢复适合 sigmoid/SiLU 的输入方差，让 MLP 真正利用非线性。

## 5. 从 Transformer 到 nTransformer

将标准 Transformer 转换为 nTransformer，可以归纳为以下步骤：

1. 移除 LayerNorm、RMSNorm 以及最终归一化层；
2. 每次训练更新后，归一化输入/输出 Embedding 和 Attention、MLP 投影矩阵；
3. 使用带 $\alpha_A$、$\alpha_M$ 的球面残差更新替代普通残差相加；
4. 归一化 $q$、$k$，并将 Attention softmax 缩放从 $1/\sqrt{d_k}$ 改为 $\sqrt{d_k}$；
5. 为 Attention、MLP 中间状态和输出 logits 增加可学习缩放参数；
6. 移除 weight decay 和 learning-rate warmup。

论文还为缩放参数区分“前向初始值”和“优化尺度”。若训练参数记为 $s_a$，前向传播使用

$$
\widehat{s}_a=s_a\frac{s_{a,\text{init}}}{s_{a,\text{scale}}}.
$$

这样可以在不改变全局学习率的情况下，通过 $s_{a,\text{scale}}$ 控制该参数在 Adam 中的有效学习率。

### 5.1 实现时容易忽略的问题

附录特别强调：归一化的不仅应是前向传播当前读取的模型参数，也必须包括优化器真正更新的参数。在混合精度训练中，优化器可能维护 FP32 master weights，而模型前向使用 BF16 参数。如果只归一化 BF16 副本，下一次 optimizer step 仍会从未归一化的 master weights 更新，单位范数约束实际上会失效。

因此，可靠实现至少需要保证：

- optimizer step 后，对优化器对应的主参数执行归一化；
- 参数同步或类型转换后，前向使用的参数与主参数保持一致；
- 分布式切分参数时，范数必须沿完整 Embedding 维度正确计算，而不是只在局部 shard 上计算。

### 5.2 消融实验带来的简化选择

附录 A.9 表明 nGPT 的一般形式可以进一步简化：

- 将逐元素缩放向量替换为单个可学习标量，验证损失通常只变化约 $0.3\%$；
- 固定 $s_{qk}$、$s_u$ 和 $s_\nu$，模型仍能取得接近完整版本的结果；
- 移除 QK Norm 可将单步时间从 $0.657$s 降到 $0.576$s，约节省 $12\%$，但会损害长度外推；
- 使用精确 SLERP 代替 LERP 会将单步时间增加约 $10\%$，但没有带来明显的精度收益。

因此，实际实现中优先使用 LERP；对于只关注固定上下文长度的任务，可以评估移除 QK Norm 的速度收益，但长上下文与长度外推场景建议保留。

## 6. 实验结果

论文在 OpenWebText 上训练 0.5B 和 1B 参数的 GPT 与 nGPT，并比较 1K、4K 和 8K 上下文长度。

<img class="article-figure figure-full" src="ngpt-training.png" alt="nGPT 与 GPT 的训练收敛速度对比">

主要结果包括：

- 在 4K 上下文、1B 参数设置下，nGPT 训练约 20K 次迭代即可达到 GPT 约 200K 次迭代的验证损失，对应约 **10 倍 token 效率提升**；
- 在 1K、4K 和 8K 上下文长度下，论文报告的训练 token 加速比分别约为 **4 倍、10 倍和 20 倍**；
- 下游任务同样呈现相似趋势，说明加速不仅体现在 perplexity，也反映在任务性能上；
- nGPT 单步计算仍有额外开销：论文实现中，4K 和 8K 上下文的单步耗时分别高约 80% 和 60%，因此 token 效率并不等同于同倍率的实际训练时间加速。

参数分析还显示，标准 GPT 的输入 Embedding 和 Attention 矩阵具有更高的条件数，部分矩阵趋向低秩；nGPT 的单位范数约束则带来了更均衡的谱分布与更好的数值条件。

## 7. 总结与思考

nTransformer 的核心不是“把所有地方都做一次归一化”，而是重新定义 Transformer 的表示与更新方式：

- 隐藏状态和参数向量只通过方向编码信息；
- Attention 与 MLP 负责提出新的目标方向；
- eigen learning rates 决定各个表示维度向目标移动多远；
- 每次更新后的归一化保证整个计算过程始终位于超球面上。

从模块设计角度看，nTransformer 把原本混合在向量范数中的表示强度、softmax 温度和残差步长拆分为显式可学习参数。这种解耦改善了优化条件，也让模型内部的更新过程更容易解释。

不过，论文目前的证据主要来自 0.5B/1B 规模和 OpenWebText。其单步计算开销、在更大模型与不同数据分布上的稳定性，以及归一化操作对高效推理内核的影响，仍需要进一步验证。

## 参考文献

Ilya Loshchilov, Cheng-Ping Hsieh, Simeng Sun, and Boris Ginsburg. **nGPT: Normalized Transformer with Representation Learning on the Hypersphere.** ICLR 2025. arXiv:2410.01131.
