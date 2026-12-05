---
title: "UniMixer：把推荐系统的三条 Scaling 路径统一起来"
description: "Attention、TokenMixer 与 FM 看似不同，本质上都可以拆成局部特征变换与全局交互模式。"
draft: true
date: 2026-12-02T12:00:00+08:00
weight: 5
tags: ["UniMixer", "Scaling Laws", "Recommendation Systems"]
categories: ["Architecture"]
summary: "UniMixer 将 Attention、TokenMixer 和 FM 放进统一的局部/全局 mixing 框架，并通过可学习的结构化矩阵提升参数与计算的 Scaling ROI。"
---

大语言模型让 Scaling Laws 成为模型设计中的核心叙事：更多参数、更多数据和更多计算，通常能够带来持续而可预测的性能提升。但在推荐系统中，“把模型做大”远比在语言模型里复杂。

原因并不只是推荐数据更加稀疏。语言模型中的 token 共享统一的表示空间，而推荐模型同时接收用户画像、商品属性、行为序列、查询特征和各种交叉特征。不同 field 的语义空间高度异构，模型需要解决的首先是**异构特征如何交互**，然后才是如何沿参数量、计算量和深度建立稳定的 scaling 曲线。

当前的大型推荐模型主要沿三条路线扩展：

- **Attention-based**：用 token-specific 的 Q/K/V 投影学习动态交互。
- **TokenMixer-based**：用规则化重排实现高效的跨 token mixing。
- **FM-based**：显式构造二阶交互，再通过堆叠与压缩扩展高阶能力。

这三类方法看上去拥有完全不同的结构。论文 [UniMixer: A Unified Architecture for Scaling Laws in Recommendation Systems](https://arxiv.org/abs/2604.00590) 提出的核心问题是：**它们是否可以被理解为同一种计算结构的不同参数化？**

## 1. 推荐系统为什么需要自己的 Scaling Block

直接把 Transformer 搬到推荐任务中并不理想。Self-Attention 默认所有 token 可以投影到共享的 Q/K/V 空间，并通过内积比较相似度；推荐特征却来自不同语义域，用户年龄、商品类目、历史行为和查询词之间并不存在天然统一的坐标系。

### 1.1 Attention：表达力强，但代价不小

异构 Attention 为每个 token 使用独立投影，从而保留 field-specific 语义。这种设计能够学习输入相关的动态交互，但也带来两个问题：

1. 计算 attention score 具有较高的计算和显存开销。
2. 在训练早期，异构输入的数值尺度可能让注意力集中于少数 token，产生过尖或缺乏区分度的交互模式，增加优化难度。

### 1.2 TokenMixer：高效，但交互规则固定

TokenMixer 将每个 token 切分成多个 head，再把来自不同 token 的同位置 head 重新拼接。它避免了 token 间的内积计算，结构规则、效率较高，但 mixing pattern 由人工规则决定，无法针对数据和场景学习。

此外，原始 TokenMixer 通常要求 token 数量 $T$ 与 head 数量 $H$ 相等，这限制了交互粒度和结构搜索空间。

### 1.3 FM：交互明确，但容易受限于低阶结构

FM 直接通过 $XX^\top$ 建模特征两两交互，解释清晰、实现高效。Wukong 等方法进一步堆叠 FM block 和线性压缩层，使其具备扩展能力。但显式低阶交互仍可能限制模型随着参数和 FLOPs 增加时的收益。

这三条路线的优缺点形成了一个有趣的互补关系：Attention 可学习但昂贵，TokenMixer 高效但固定，FM 直接但受限。UniMixer 的目标不是在三者中做选择，而是找到它们共享的结构骨架。

## 2. TokenMixer 本质上是一个置换矩阵

论文的第一个关键观察，是将规则化 TokenMixer 写成矩阵形式。把输入 $X$ 展平成向量后，TokenMixer 所做的切分与重排可以表示为：

$$
\operatorname{TokenMixer}(X)
=\operatorname{reshape}\bigl(W^{\mathrm{perm}}\operatorname{flatten}(X)\bigr).
$$

其中 $W^{\mathrm{perm}}$ 是一个大型置换矩阵。它没有学习参数，但精确编码了元素如何从原位置移动到新的 token/head 组合中。

### 2.1 置换矩阵的四个结构性质

这个矩阵具有四个重要性质：

- **可压缩**：它可以等价分解为两个较小矩阵的 Kronecker 积。
- **双随机性**：每一行和每一列的元素和都为 1。
- **稀疏性**：每一行和每一列只有一个非零元素。
- **对称性**：当 $T=H$ 时，置换矩阵是对称的；二者不等时则不一定对称。

最关键的是可压缩性：

$$
W^{\mathrm{perm}}=G\otimes I.
$$

$G$ 描述大尺度的跨组重排，$I$ 保留组内局部结构。这一步把一个规则操作变成了可以分析、压缩和参数化的线性变换，也为连接 Attention 与 FM 提供了入口。

直接学习完整的 $W^{\mathrm{perm}}$ 并不可行，因为参数量和计算量会达到 $O(T^2D^2)$。真正有价值的做法，是只学习它背后的局部与全局结构。

## 3. UniMixing：先做局部 mixing，再做全局 mixing

UniMixer 不再显式使用 token 数量与 head 数量来定义结构，而是把展平后的表示划分为多个大小为 $B$ 的 block。设总表示长度为 $L$，则共有 $L/B$ 个 block。

对第 $i$ 个 block，使用独立的局部矩阵 $W^B_i$；所有 block 之间再使用全局矩阵 $W^G$ 进行混合。计算过程可以写成两步：

$$
h_i=x_iW^B_i,
$$

$$
\operatorname{UniMixing}(X)
=\operatorname{reshape}\left(W^G[h_1;h_2;\ldots;h_{L/B}]\right).
$$

这里，$W^B_i$ 决定 block 内部的局部交互模式，$W^G$ 决定 block 之间的全局信息传播。

### 3.1 为什么这种计算顺序更高效

如果先重建完整的 Kronecker 大矩阵，再与输入相乘，仍然会生成尺寸为 $L\times L$ 的中间变量。UniMixer 改变计算顺序：先分别完成每个 block 的局部乘法，再用 $W^G$ 聚合所有局部输出。

这一等价变换将计算复杂度从：

$$
O(L^2)
$$

降低为：

$$
O\left(\frac{L^2}{B}+LB\right),
$$

同时避免创建完整大矩阵，降低训练与推理阶段的显存压力。更重要的是，$T=H$ 的约束不再存在，局部粒度和全局交互范围可以独立设计。

## 4. 一个统一的异构特征交互视角

UniMixer 最有启发性的部分，是将现有三类 scaling block 写成同一个抽象形式：

$$
\operatorname{Mix}(X)
=G(X,W^G)\,L(X,W^B).
$$

$L(X,W^B)$ 表示对每个 token 或 block 进行的局部特征变换，$G(X,W^G)$ 表示 token-to-token 或 block-to-block 的全局交互强度。

### 4.1 Attention 在这个框架中是什么

在 Heterogeneous Attention 中，token-specific 的 Value projection 对应局部 mixing；由 Q/K 内积和 softmax 得到的 attention map 对应全局 mixing。它的全局交互模式依赖当前输入，是动态的。

### 4.2 TokenMixer 在这个框架中是什么

TokenMixer 的局部变换主要来自切分和重排，而全局 mixing 由固定矩阵 $G$ 决定，与输入内容无关。它牺牲输入自适应性，换取规则结构和更低成本。

### 4.3 FM 在这个框架中是什么

FM 的核心交互 $XX^\top$ 同样可以理解为一种全局 mixing pattern。当 Attention 的 Q/K 投影退化为恒等映射、Value 不再依赖当前 hidden state 时，Attention 可以退化到类似 FM 的交互形式。

从这个角度看，三类模型真正的差别不再是“用不用 Attention”，而是两个更基本的问题：

1. 局部 mixing 是否为每个异构特征提供独立变换？
2. 全局 mixing 是输入相关的动态模式，还是参数化／规则化的静态模式？

这给 scaling block 的设计提供了连续空间，而不是三个彼此隔离的选项。

## 5. 如何让 mixing 矩阵可学习又保持结构

参数化之后，$W^G$ 与 $W^B_i$ 不应变成完全自由的稠密矩阵，否则结构先验和效率优势都会消失。UniMixer 使用三类约束保持 TokenMixer 的有益性质：

- **Sinkhorn-Knopp 迭代**：交替归一化行与列，使矩阵接近双随机矩阵。
- **温度系数**：控制交互分布的尖锐程度；温度越低，矩阵越稀疏。
- **对称化**：使用矩阵与其转置的平均，显式施加对称约束。

低温能够产生更明确、更稀疏的交互，但也会让梯度变弱或不稳定。论文采用温度退火，或先在高温下完成 warm-up，再用高温模型权重初始化低温训练。

消融实验说明这些约束不是装饰：移除温度系数带来的 AUC 降幅最大，去掉模型 warm-up、对称约束或 block-specific 局部矩阵也都会降低性能。

## 6. UniMixer-Lite：把参数花在更有回报的位置

当 block 粒度变细时，局部矩阵数量会快速增加，全局矩阵也会变大。UniMixer-Lite 对两部分分别压缩：

### 6.1 局部 mixing 使用基矩阵组合

不同 block 的局部交互往往存在冗余。UniMixer-Lite 不再为每个 block 保存完整独立矩阵，而是学习少量基矩阵 $Z_1,\ldots,Z_b$，再为每个 block 学习组合权重：

$$
W^{B*}_i=\operatorname{SK}\left(\sum_{\ell=1}^{b}\omega_{i\ell}Z_\ell\right).
$$

这样既保留 block-specific 的交互模式，又共享底层局部结构。

### 6.2 全局 mixing 使用低秩分解

全局矩阵使用 $A^GB^G$ 进行低秩近似，再通过 Sinkhorn-Knopp 恢复结构约束：

$$
W^{G*}=\operatorname{SK}(A^GB^G).
$$

这一设计同时保留了 TokenMixer 的低参数全局交互和 Attention 的异构局部变换。实验还发现，在相同参数预算下，增加局部基矩阵数量通常比单纯增加全局矩阵秩带来更高的 AUC 收益。这暗示局部异构交互可能拥有更高的 scaling ROI。

## 7. 深度扩展为何需要稳定结构

推荐模型的 scaling 不只发生在宽度上。论文引入 SiameseNorm，以两个耦合表示流协调 Pre-Norm 与 Post-Norm 的优点，从而改善深层堆叠时的训练稳定性。

实验中，RankMixer 从 2 层增加到 4 层后性能下降，而 UniMixer-Lite 从 2、4 到 8 个 block 仍保持提升。4-block UniMixer-Lite 相比 2-block 版本，AUC 和 UAUC 分别提高约 0.1575% 和 0.1818%。这一结果说明，对 UniMixer-Lite 而言，**沿深度 scaling 比单纯沿宽度增加容量更有效**。

## 8. Scaling Law：重要的不只是绝对 AUC

论文使用快手广告投放场景中超过 7 亿条用户样本进行训练，数据覆盖数值、ID、交叉和序列等数百个异构特征。离线指标包括 AUC、UAUC、参数量和 FLOPs。

在约一亿参数的对比中，UniMixer 与 UniMixer-Lite 在更小参数预算下超过 Heterogeneous Attention、HiFormer、Wukong、FAT、RankMixer 和 TokenMixer-Large。更值得关注的是，三类模型都呈现出清晰的幂律 scaling 趋势：

$$
\Delta\mathrm{AUC}=a\cdot C^\alpha,
$$

其中 $C$ 可以是参数量或 FLOPs，$\alpha$ 决定性能随计算资源增长的斜率。

按参数量拟合时，RankMixer、UniMixer 和 UniMixer-Lite 的指数分别约为：

$$
0.1160,\qquad 0.1320,\qquad 0.1419.
$$

按 FLOPs 拟合时，三者的指数约为：

$$
0.1166,\qquad 0.1257,\qquad 0.1353.
$$

UniMixer-Lite 同时获得最大的 scaling 系数和指数。这意味着它的优势不仅是当前点位上的 AUC 更高，而且**每增加一单位模型容量，能够获得更高的边际收益**。

线上 A/B 测试进一步在多个快手广告场景中验证该架构。以 30 天累计活跃天数（CAD）衡量用户参与度，多个场景的 D1-D30 CAD 平均提升超过 15%。

## 9. 对推荐模型设计的启示

UniMixer 最重要的价值，并不是给出一个新的“大模型 block”，而是提供了一种可组合的设计语言。

### 9.1 不要把 Scaling ROI 等同于参数量

参数增加在哪里，决定了参数是否有用。实验中，增加局部 mixing 的基数量比增加全局低秩矩阵的 rank 更有效；沿深度堆叠 UniMixer-Lite 也比单纯加宽更有效。Scaling 的核心应当是寻找高 ROI 子结构，而不是均匀扩大所有模块。

### 9.2 动态交互并非总是必要

Attention 的输入相关全局 mixing 提供强表达力，但也引入计算成本和优化风险。UniMixer 说明，参数化但输入无关的全局 mixing 配合异构局部变换，也能够获得很强的 scaling 效率。模型设计应根据场景判断：究竟需要内容自适应路由，还是需要稳定、可学习的结构化混合。

### 9.3 结构约束可以提升，而不只是限制表达力

双随机性、稀疏性和对称性看似缩小了函数空间，却提高了优化稳定性和交互可辨识性。低温矩阵带来的性能收益表明，在推荐特征交互中，明确而稀疏的路由可能比无约束稠密交互更有效。

## 10. 开放问题

UniMixer 已经统一了特征交互层面的三条 scaling 路径，但仍有几条值得继续探索的方向：

- 全局 mixing 是否应根据样本、任务或场景动态切换？
- block size、基矩阵数量、低秩 rank 和深度能否由 Scaling ROI 自动搜索？
- 特征交互与长序列建模能否共享同一套局部/全局 mixing 表达？
- 在生成式推荐中，结构化 mixing 能否替代部分昂贵 Attention？

这篇论文给出的答案不是“Attention、TokenMixer 和 FM 谁更好”，而是更基础的一层：**它们都是局部表示变换与全局信息混合的不同组合。** 一旦站在这个统一视角上，推荐系统的 scaling block 就不再是几个离散架构，而成为一个可以围绕性能、参数、FLOPs 和训练稳定性共同优化的连续设计空间。

