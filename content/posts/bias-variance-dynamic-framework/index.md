---
title: "从偏差-方差视角重新审视样本选择偏差"
date: 2025-11-26
weight: 4
tags: ["Recommendation Systems", "Sample Selection Bias", "Missing Not At Random"]
categories: ["Machine Learning"]
summary: "偏差-方差联合优化的细粒度动态框架"
---


## 1. 导读
在诸如推荐系统、展示广告等多数实际应用中，所收集的数据往往包含缺失值，并且这些缺失值通常并非随机缺失，这会使模型的预测性能变差。一些现有的估计器和正则化器试图实现无偏估计以提升模型的预测性能。然而，当倾向得分趋于零时，这些方法的方差和泛化误差界通常是无界的，从而损害了它们的稳定性和鲁棒性。在本文中，我们首先从理论层面揭示了正则化技术的局限性。此外，我们进一步阐明，对于广义形式的估计器，其无偏性必然会导致方差和泛化误差无界。这些一般性规律启示我们，预估模型的设计并非仅仅关乎消除偏差、减小方差或者简单地实现偏差-方差的权衡。我们基于这些理论发现，从一个全新的视角重新审视对于非随机缺失数据预估建模的本质——偏差和方差的定量联合优化。本工作提出细粒度动态学习框架来联合优化偏差和方差，该框架能够依据预先定义的目标函数为每个用户-商品对自适应地选择合适的估计器。通过这种操作，模型的泛化误差界和方差降低并从理论层面保证了预估模型方差和泛化误差有界，进一步提高模型在随机缺失数据上的泛化能力。

论文题目：[Fine-Grained Dynamic Framework for Bias-Variance Joint Optimization on Data Missing Not at Random](https://proceedings.neurips.cc/paper_files/paper/2024/file/bc75254bc4b8b42f401d0ab5d6e9aa4b-Paper-Conference.pdf)

## 2. 背景介绍
在几乎所有的实际应用场景中，我们所收集的数据存在一定概率的部分缺失情况。具有相同缺失概率的特殊情形被称为随机缺失（MAR）。然而，在在线推荐、搜索和展示广告领域，存在大量非随机缺失（MNAR）的点击、转化和评级记录，样本缺失的概率各不相同，即存在倾向性。例如，在推荐系统中，用户通常会点击他们可能购买的物品，而对购买意愿较低的其他物品则予以忽略。因此，所观察到的点击和转化数据属于 MNAR 类型，并非代表性样本。当使用 MNAR 数据来训练模型时，该模型在 MAR 数据上的预测表现通常难以令人接受。这是因为 MNAR 数据给预测模型引入了样本选择偏差。

为了消除样本选择偏差，研究人员提出了许多偏差校正的估计器（如基于误差插补的（EIB）方法、逆倾向加权（IPW/IPS）技术、双重鲁棒（DR）方法等）。然而，在几乎所有的偏差校正方法中，**较小的倾向性分数导致了高方差和泛化误差界**。因此，研究者提出了各种方法来降低估计方差并提高模型稳定性。尽管如此，当倾向性趋于零时，它们仍然具有无穷的方差和泛化边误差界，这对于模型的泛化性能会产生较大的影响。对于由小倾向性引起的高方差和泛化边界，一些方法通过牺牲无偏性而采用归一化技术，例如，归一化IPS（SNIPS），稳定DR（SDR）、MRDR等。此外，之前的大多数工作只关注通过设计估计器或正则化器来减少方差或消除偏差，而忽视了估计器设计中偏差-方差的关系和本质。

## 3. 正则化技术和目前纠偏估计器的局限性

### 3.1 非随机缺失数据

定义用户集合和商品集合为

$$
\mathcal{U}=\{u_1,u_2,\ldots,u_M\},\qquad
\mathcal{I}=\{i_1,i_2,\ldots,i_N\}.
$$

所有用户—商品对的集合表示为 $\mathcal{D}=\mathcal{U}\times\mathcal{I}$，标签矩阵和预估矩阵分别表示为 $Y\in\mathbb{R}^{M\times N}$ 和 $\hat{Y}\in\mathbb{R}^{M\times N}$。其中，预测任务包含用户评分预估、点击率（CTR）预估、转化率（CVR）预估等。$Y$ 和 $\hat{Y}$ 中的每个元素 $y_{u,i}$ 和 $\hat{y}_{u,i}$，分别为用户 $u$ 对商品 $i$ 的真实标签和预测输出。

一般情况下，标签矩阵 $Y$ 不可能被全部观测到。样本是否被观测用变量 $o_{u,i}\in\{0,1\}$ 表示，考虑到无缺失样本的情况，则 $\hat{Y}$ 的预测不准确度定义为

$$
L_{\mathrm{real}}(\hat{Y},Y)
=\frac{1}{MN}\sum_{u=1}^{M}\sum_{i=1}^{N}e_{u,i}
=\frac{1}{|\mathcal{D}|}\sum_{(u,i)\in\mathcal{D}}e_{u,i}.
$$

其中，$e_{u,i}$ 为预测误差。预测问题的目标是最小化上述预测不准确度 $L_{\mathrm{real}}$。事实上，只有观测标签集合 $Y^O$ 能被用于建模。朴素预估方法通过建立模型最小化如下所示的预测不准确度：

$$
L_{\mathrm{naive}}(\hat{Y},Y^O)
=\frac{1}{|\mathcal{O}|}\sum_{(u,i)\in\mathcal{O}}e_{u,i}
=\frac{1}{|\mathcal{O}|}\sum_{(u,i)\in\mathcal{D}}o_{u,i}e_{u,i}.
$$

如果每个样本缺失的概率相同，那么上述朴素预估方法是无偏的。但是，如果使用的样本是 MNAR 的，那么上述估计器是有偏的。

考虑到 MNAR 数据带来的样本选择偏差问题，研究人员提出了多种无偏估计方法来克服这个问题，如 EIB、IPS/IPW、DR，以及它们的各种变体。EIB、IPS、DR 估计器的损失函数如下：

$$
\begin{aligned}
L_{\mathrm{EIB}}(\hat{Y},Y^O)
&=\frac{1}{|\mathcal{D}|}\sum_{(u,i)\in\mathcal{D}}
\left[o_{u,i}e_{u,i}+(1-o_{u,i})\hat{e}_{u,i}\right],\\[6pt]
L_{\mathrm{IPS}}(\hat{Y},Y^O)
&=\frac{1}{|\mathcal{D}|}\sum_{(u,i)\in\mathcal{D}}
\frac{o_{u,i}}{\hat{p}_{u,i}}e_{u,i},\\[6pt]
L_{\mathrm{DR}}(\hat{Y},Y^O)
&=\frac{1}{|\mathcal{D}|}\sum_{(u,i)\in\mathcal{D}}
\left[\hat{e}_{u,i}+\frac{o_{u,i}}{\hat{p}_{u,i}}
\left(e_{u,i}-\hat{e}_{u,i}\right)\right].
\end{aligned}
$$

其中，$\hat{e}_{u,i}=w|\hat{y}_{u,i}-\gamma|$ 为缺失数据的 MAE 插补误差，$\hat{e}_{u,i}=w(\hat{y}_{u,i}-\gamma)^2$ 为缺失数据的 MSE 插补误差，$w$ 和 $\gamma$ 为超参数，$\hat{p}_{u,i}\in(0,1)$ 为倾向性分数。对于 naive、EIB、IPW/IPS、DR 方法，其偏差和方差如下表所示。

<div class="math-table-wrap">
<table class="math-table">
  <thead>
    <tr><th>模型</th><th>偏差</th><th>方差</th></tr>
  </thead>
  <tbody>
    <tr>
      <td>naive</td>
      <td>$\displaystyle \frac{1}{|\mathcal{O}|}\sum_{(u,i)\in\mathcal{D}}(1-p_{u,i})e_{u,i}$</td>
      <td>$\displaystyle \frac{1}{|\mathcal{O}|^2}\sum_{(u,i)\in\mathcal{D}}p_{u,i}(1-p_{u,i})e_{u,i}^2$</td>
    </tr>
    <tr>
      <td>EIB</td>
      <td>$\displaystyle \frac{1}{|\mathcal{D}|}\sum_{(u,i)\in\mathcal{D}}(1-p_{u,i})\delta_{u,i}$</td>
      <td>$\displaystyle \frac{1}{|\mathcal{D}|^2}\sum_{(u,i)\in\mathcal{D}}p_{u,i}(1-p_{u,i})\delta_{u,i}^2$</td>
    </tr>
    <tr>
      <td>IPS</td>
      <td>$\displaystyle \frac{1}{|\mathcal{D}|}\sum_{(u,i)\in\mathcal{D}}\Delta_{u,i}e_{u,i}$</td>
      <td>$\displaystyle \frac{1}{|\mathcal{D}|^2}\sum_{(u,i)\in\mathcal{D}}\frac{p_{u,i}(1-p_{u,i})}{\hat{p}_{u,i}^{\,2}}e_{u,i}^2$</td>
    </tr>
    <tr>
      <td>DR</td>
      <td>$\displaystyle \frac{1}{|\mathcal{D}|}\sum_{(u,i)\in\mathcal{D}}\Delta_{u,i}\delta_{u,i}$</td>
      <td>$\displaystyle \frac{1}{|\mathcal{D}|^2}\sum_{(u,i)\in\mathcal{D}}\frac{p_{u,i}(1-p_{u,i})}{\hat{p}_{u,i}^{\,2}}\delta_{u,i}^2$</td>
    </tr>
  </tbody>
</table>
</div>

其中，

$$
\Delta_{u,i}=1-\frac{p_{u,i}}{\hat{p}_{u,i}},
\qquad
\delta_{u,i}=e_{u,i}-\hat{e}_{u,i}.
$$

通常来说，插补误差预估模型的学习也涉及 MNAR 问题。一些联合学习算法，如 DR-JL 等，使用倾向模型来克服这个问题。因此，倾向性估计在无偏性和稳健性方面具有关键作用。此外，很难准确估计所有用户—商品对的插补误差，因此也很难实现 EIB 估计器的无偏性。如果倾向性估计 $\hat{p}_{u,i}$ 是准确的，即 $\hat{p}_{u,i}=p_{u,i}$，那么 IPS 和 DR 估计器是无偏的。

实际应用中，对于一个新的数据集，我们无法事先知道该数据集中倾向概率的范围。因此，一个新的数据集可能会引入极小的倾向概率，导致 IPS 和 DR 的方差非常大，破坏估计器预测性能的稳定性，尤其是对于较大的数据集。这对于实际工业场景是不可接受的。

根据表格中给出的各个估计器偏差和方差的表达式，倾向性越小，方差越大。当倾向性分数趋于零时，方差趋于无穷大。同样，其他基于 IPS 和 DR 的无偏估计方法的方差也是无界的。另一方面，虽然在预测误差 $e_{u,i}$ 有界时，naive 方法和 EIB 方法的方差是有界的，但要实现无偏估计却很困难，甚至是不可能的。

### 3.2 正则化技术和静态估计器的局限性

定义具有正则化项的估计器一般形式为

$$
L_{\mathrm{Est+Reg}}
=\underbrace{\frac{1}{|\mathcal D|}\sum_{(u,i)\in\mathcal D}
\left[f(o_{u,i},\hat p_{u,i})e_{u,i}
+g(o_{u,i},\hat p_{u,i})\hat e_{u,i}\right]}_{L_{\mathrm{Est}}}
+\lambda\underbrace{\frac{1}{|\mathcal D|}\sum_{(u,i)\in\mathcal D}
h(o_{u,i},\hat p_{u,i})}_{L_{\mathrm{Reg}}}.
$$

其中，函数 $f(\cdot,\cdot)\neq0$ 满足 $f(0,\hat p_{u,i})=0$，$g(\cdot,\cdot)$ 和 $h(\cdot,\cdot)$ 是关于 $o$ 和 $\hat p_{u,i}$ 的函数。$L_{\mathrm{Est}}$ 和 $L_{\mathrm{Reg}}$ 分别是估计器和正则化器的预测不准确性；对于所有用户—商品对，它们满足

$$
f(o_{u,i},\hat p_{u,i})e_{u,i}
+g(o_{u,i},\hat p_{u,i})\hat e_{u,i}\ge0,
\qquad
h(o_{u,i},\hat p_{u,i})\ge0,
$$

且 $\lambda>0$ 为标量权重。上述表达式涵盖了现有的大部分估计器，涉及 EIB、IPS、DR、MRDR、TDR、MIS、IPS/DR-SV 以及其他基于 IPS 和 DR 方法的估计器。另一方面，几乎所有现有的正则化设计，包括 SV、MIS、BMSE 等正则化方法，都可以转化为 $L_{\mathrm{Reg}}$ 给出的一般形式。在以前的工作中，正则化技术在一定程度上降低了估计器的方差并改善了泛化性能。然而，它仍然有一些不可避免的局限性：

- <strong class="screenshot-emphasis">对于具有正则化项的一般估计器 $L_{\mathrm{Est+Reg}}$，在不牺牲无偏性的同时减少方差是不可能的。</strong>
- <strong class="screenshot-emphasis">正则化方法 $L_{\mathrm{Reg}}$ 无法保证估计器方差和泛化误差是有界的。</strong>

根据之前的研究工作和本工作得到的理论结果，正则化技术在一定程度上可以减少方差，但不能使估计器具有有界方差和泛化误差界。或者说，正则化技术对改善模型预测和泛化性能的影响是有限的。

对于估计器 $L_{\mathrm{Est}}$，大量的方法追求无偏估计或者追求估计方差的减少，再或者通过手动设计估计器来实现偏差和方差的简单折衷。本工作发现一般形式的估计器存在如下局限：

- <strong class="screenshot-emphasis">对于一般形式的估计器 $L_{\mathrm{Est}}$，估计器的无偏性将不可避免地导致无界方差和泛化误差界。</strong>

这说明，对于广义形式的估计器来说，无偏性和有界方差、泛化误差不可兼得。

**问题1：模型的性能是否和模型的无偏性完全等价？什么最能表现模型的预估性能？**

**问题2：无偏模型一定是性能最好的吗？我们为什么要纠偏？**

**问题3：非随机缺失数据问题的本质究竟是什么？如何解决？**

因此，估计器设计的核心目标不应只是消除偏差、减小方差，或实现静态的偏差—方差折衷，而应对偏差和方差进行定量联合优化。为此，需要一个能够从用户—商品对粒度选择合适估计器的动态估计框架，以直接最小化模型的泛化误差。

## 4. 细粒度动态框架设计

基于 IPS 和 DR 的动态学习框架定义为

$$
L_{\mathrm{D\text{-}IPS}}
=\frac{1}{|\mathcal D|}\sum_{(u,i)\in\mathcal D}
\frac{o_{u,i}}{f^{\alpha_{u,i}}(\hat p_{u,i})}e_{u,i},
\qquad
L_{\mathrm{D\text{-}DR}}
=\frac{1}{|\mathcal D|}\sum_{(u,i)\in\mathcal D}
\left(\hat e_{u,i}
+\frac{o_{u,i}}{f^{\alpha_{u,i}}(\hat p_{u,i})}\delta_{u,i}\right).
$$

其中，$f(\cdot)$ 是待设计函数，$\alpha\in[0,1]$ 是可优化参数。当 $f(\hat p_{u,i})=\hat p_{u,i}$ 且 $\alpha_{u,i}=1$ 时，D-IPS 和 D-DR 分别等价于原始 IPS 和 DR 估计器，具有无偏性；当 $f(\hat p_{u,i})=\hat p_{u,i}$ 且 $\alpha_{u,i}=0$ 时，二者分别等价于 $\frac{|\mathcal O|}{|\mathcal D|}L_{\mathrm{naive}}$ 和 EIB 方法，具有有界方差和泛化误差界。

函数 $f(\hat p_{u,i})$ 是倾向性分数的映射，其设计遵循两个原则：

- **保序性**：$f(\hat p_{u,i})>\hat p_{u,i}$，且函数单调递增并满足 $f(0)=0$、$f(1)=1$。
- **同阶性**：$\displaystyle \lim_{\hat p_{u,i}\to0}\frac{\hat p_{u,i}}{f(\hat p_{u,i})}=C$，其中 $C>0$ 为常数。

符合上述设计原则的一些具体函数表达式及其偏差决定因子、方差决定因子如下表所示。

<div class="math-table-wrap">
<table class="math-table">
  <thead>
    <tr>
      <th>$f(\hat p_{u,i})$</th>
      <th>$\hat p_{u,i}$</th>
      <th>$\dfrac{\sin(\hat p_{u,i})}{\sin(1)}$</th>
      <th>$\dfrac{\log(\hat p_{u,i}+1)}{\log(2)}$</th>
      <th>$\dfrac{\tanh(\hat p_{u,i})}{\tanh(1)}$</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>$h_B$</td>
      <td>$1-\dfrac{p_{u,i}}{\hat p_{u,i}^{\alpha_{u,i}}}$</td>
      <td>$1-\dfrac{p_{u,i}\sin^{\alpha_{u,i}}(1)}{\sin^{\alpha_{u,i}}(\hat p_{u,i})}$</td>
      <td>$1-\dfrac{p_{u,i}\log^{\alpha_{u,i}}(2)}{\log^{\alpha_{u,i}}(\hat p_{u,i}+1)}$</td>
      <td>$1-\dfrac{p_{u,i}\tanh^{\alpha_{u,i}}(1)}{\tanh^{\alpha_{u,i}}(\hat p_{u,i})}$</td>
    </tr>
    <tr>
      <td>$h_V$</td>
      <td>$\dfrac{p_{u,i}(1-p_{u,i})}{\hat p_{u,i}^{2\alpha_{u,i}}}$</td>
      <td>$\dfrac{p_{u,i}(1-p_{u,i})\sin^{2\alpha_{u,i}}(1)}{\sin^{2\alpha_{u,i}}(\hat p_{u,i})}$</td>
      <td>$\dfrac{p_{u,i}(1-p_{u,i})\log^{2\alpha_{u,i}}(2)}{\log^{2\alpha_{u,i}}(\hat p_{u,i}+1)}$</td>
      <td>$\dfrac{p_{u,i}(1-p_{u,i})\tanh^{2\alpha_{u,i}}(1)}{\tanh^{2\alpha_{u,i}}(\hat p_{u,i})}$</td>
    </tr>
  </tbody>
</table>
</div>

相应的偏差决定因子和方差决定因子可以统一写为

$$
h_B^{\mathrm{Est}}(\hat p,p,\alpha)
=1-\frac{p}{f^\alpha(\hat p)},
\qquad
h_V^{\mathrm{Est}}(\hat p,p,\alpha)
=\frac{p(1-p)}{f^{2\alpha}(\hat p)}.
$$

因此，D-IPS 与 D-DR 的偏差分别为

$$
\operatorname{Bias}(L_{\mathrm{D\text{-}IPS}})
=\frac{1}{|\mathcal D|}
\left|\sum_{(u,i)\in\mathcal D}
h_B^{\mathrm{Est}}(\hat p_{u,i},p_{u,i},\alpha_{u,i})e_{u,i}\right|,
$$

$$
\operatorname{Bias}(L_{\mathrm{D\text{-}DR}})
=\frac{1}{|\mathcal D|}
\left|\sum_{(u,i)\in\mathcal D}
h_B^{\mathrm{Est}}(\hat p_{u,i},p_{u,i},\alpha_{u,i})\delta_{u,i}\right|.
$$

对应的方差为

$$
\operatorname{V}_{O}[L_{\mathrm{D\text{-}IPS}}]
=\frac{1}{|\mathcal D|^2}\sum_{(u,i)\in\mathcal D}
h_V^{\mathrm{Est}}(\hat p_{u,i},p_{u,i},\alpha_{u,i})e_{u,i}^2,
$$

$$
\operatorname{V}_{O}[L_{\mathrm{D\text{-}DR}}]
=\frac{1}{|\mathcal D|^2}\sum_{(u,i)\in\mathcal D}
h_V^{\mathrm{Est}}(\hat p_{u,i},p_{u,i},\alpha_{u,i})\delta_{u,i}^2.
$$

其泛化误差界可表示为

$$
L_{\mathrm{D\text{-}IPS}}(\hat Y,Y^O)
+\underbrace{\sum_{(u,i)\in\mathcal D}
\frac{|h_B^{\mathrm{Est}}(\hat p_{u,i},p_{u,i},\alpha_{u,i})|\bar e_{u,i}}
{|\mathcal D|}}_{\text{Bias term}}
+\underbrace{h_G^{\mathrm{Est}}(e_{u,i}^{+})}_{\text{Variance term}},
$$

$$
L_{\mathrm{D\text{-}DR}}(\hat Y,Y^O)
+\underbrace{\sum_{(u,i)\in\mathcal D}
\frac{|h_B^{\mathrm{Est}}(\hat p_{u,i},p_{u,i},\alpha_{u,i})|\bar\delta_{u,i}}
{|\mathcal D|}}_{\text{Bias term}}
+\underbrace{h_G^{\mathrm{Est}}(\delta_{u,i}^{+})}_{\text{Variance term}},
$$

其中，

$$
h_G^{\mathrm{Est}}(z_{u,i}^{+})
=\sqrt{\frac{\log(2|\mathcal H|)}{2|\mathcal D|^2}
\sum_{(u,i)\in\mathcal D}
\left(\frac{z_{u,i}^{+}}{f^{\alpha_{u,i}}(\hat p_{u,i})}\right)^2}.
$$

函数 $h_B^{\mathrm{Est}}$ 和 $h_V^{\mathrm{Est}}$ 分别决定偏差和方差的大小，因此也被称为偏差决定因子与方差决定因子。由下图可以看到，$h_B^{\mathrm{Est}}$ 随 $\alpha_{u,i}$ 增大而单调递减，而 $h_V^{\mathrm{Est}}$ 随 $\alpha_{u,i}$ 增大而单调递增。

<img src="image.png" alt="偏差决定因子、方差决定因子与联合优化目标" class="article-figure figure-half">

## 5. 偏差—方差定量联合优化

根据 $h_B^{\mathrm{Est}}$ 和 $h_V^{\mathrm{Est}}$ 的单调性，偏差—方差折衷可以被定量形式化为

$$
\operatorname{Objective}
=\min_{\alpha_{u,i}}
\left\{w_1\operatorname{Bias}(L(\alpha_{u,i}))
+w_2\operatorname{V}_{O}[L(\alpha_{u,i})]\right\},
\quad \text{s.t. }0\le\alpha_{u,i}\le1.
$$

其中，$w_1$ 和 $w_2$ 分别为偏差和方差的权重。考虑偏差与方差的决定因子，上述问题可以转换为

$$
\operatorname{Objective}^{\mathrm{opt}}
=\min_{\alpha_{u,i}}
\left\{w_1E_B\!\left(h_B^{\mathrm{Est}}(\alpha_{u,i})\right)
+w_2E_V\!\left(h_V^{\mathrm{Est}}(\alpha_{u,i})\right)\right\},
\quad \text{s.t. }0\le\alpha_{u,i}\le1.
$$

由于 $f(\hat p_{u,i})$ 的设计保证 $h_B^{\mathrm{Est}}\ge0$ 且 $h_V^{\mathrm{Est}}\ge0$，优化目标可进一步简化为

$$
\operatorname{Objective}^{\mathrm{opt}}
=\min_{\alpha_{u,i}}
\left\{w_1h_B^{\mathrm{Est}}(\alpha_{u,i})
+w_2h_V^{\mathrm{Est}}(\alpha_{u,i})\right\}.
$$

由此可以直接得到最优参数的解析解：

$$
\alpha_{u,i}^{\mathrm{opt}}
=\min\left\{
\max\left\{
\frac{\ln\!\left(\frac{2w_2}{w_1}(1-p_{u,i})\right)}
{\ln f(\hat p_{u,i})},0\right\},1\right\}.
$$

该优化不增加额外搜索复杂度，同时能够实现样本级的偏差—方差定量优化。由解析解还可得到：

- <strong class="screenshot-emphasis">如果动态估计器采用 $\alpha_{u,i}^{\mathrm{opt}}$ 作为参数，则对应的方差和泛化误差是有界的。</strong>

## 6. 广义纠偏框架

通过引入优化参数 $\beta$，可以把多种基础纠偏算法放入同一个统一框架，并通过 $\alpha$ 与 $\beta$ 为每个样本选择合适的纠偏路径：

$$
\color{#315a8c}{
L_{\mathrm{D\text{-}Debiased}}
=\frac{1}{|\mathcal D|}\sum_{(u,i)\in\mathcal D}
\left(
\frac{o_{u,i}}{f^{\alpha_{u,i}}(\hat p_{u,i})}e_{u,i}
+\beta\left(1-\frac{o_{u,i}}{f^{\alpha_{u,i}}(\hat p_{u,i})}\right)
\hat e_{u,i}
\right)
}.
$$

在参数空间的四个角点上，该框架分别退化为 naive、EIB、IPW 和 DR；内部点则对应不同程度的动态偏差校正。

<img src="image2.png" alt="由 alpha 与 beta 参数化的统一纠偏框架" class="article-figure figure-third">

## 7. 实验结果

### 7.1 性能比较

实验使用三个同时具有 MNAR 和 MAR 样本的真实数据集：COAT 包含 290 名用户对 300 件外套的 4,640 个 MAR 评分和 960 个 MNAR 评分；Yahoo! R3 包含 15,400 名用户对 1,000 首歌曲的 54,000 个 MAR 评分和 311,704 个 MNAR 评分；KuaiRec 包含 1,411 名用户对 3,327 个视频的 4,676,570 条观看比率记录。COAT 和 Yahoo! R3 中，大于 3 的评分被二值化为 1，否则为 0；KuaiRec 中，观看率小于 2 时被二值化为 0，否则为 1。

动态估计器与多种基线方法的结果如下。总体上，D-IPS、D-DR 及其联合学习变体能够在多个数据集和指标上稳定提升原始估计器性能。

![动态估计器与基线方法的性能比较](image3.png)

### 7.2 消融实验

实验进一步研究不同权重和不同函数形式对动态估计器的影响。四种具体函数形式的权重设置为 $w_1=1$、$w_2\in\{0.02,0.04,0.06,0.08,1\}$，最优参数由权重比 $w_2/w_1$ 决定，因此重点考察权重比对模型性能和方差的影响。

<img src="image4.png" alt="不同权重比下动态估计器的 AUC 曲线" class="article-figure figure-three-quarters">

图中四个子图分别对应

$$
\text{(a) }\hat p_{u,i}^{\alpha},\quad
\text{(b) }\left(\frac{\sin(\hat p_{u,i})}{\sin 2}\right)^{\alpha},\quad
\text{(c) }\left(\frac{\log(\hat p_{u,i}+1)}{\log 2}\right)^{\alpha},\quad
\text{(d) }\left(\frac{\tanh(\hat p_{u,i})}{\tanh 2}\right)^{\alpha}.
$$

对于 D-IPS、D-IPS-AT、D-DR、D-DR-JL 和 D-MRDR-JL，性能随着权重比增大通常先升后降；同时，方差往往在泛化性能达到最高时接近最小。由于权重比较小，动态估计器的偏差也较小，因此其无偏性并不与模型性能完全等价。由泛化误差表达式可知，偏差—方差联合优化能够同时最小化估计器的泛化误差，从而进一步提升模型性能。对于 SNIPS，方差减小则可能表现出不同的性能趋势。

在相同权重比 $w_2/w_1=0.1$ 下，实验还比较了不同函数形式。几乎所有动态估计器都优于对应的原始纠偏方法，进一步说明动态学习机制能够显著提高基础估计器的性能。

![不同倾向性映射函数下的消融结果](image5.png)

## 8. 结论

据我们所知，这是第一个揭示估计器设计本质的工作。该工作指出，估计器设计的本质不仅仅是消除偏差、降低方差或实现简单的偏差—方差权衡，而是同时定量优化偏差和方差。此外，该工作还阐述了通用正则化技术和静态估计器的局限性。

基于偏差和方差之间关系的一般规律，我们提出了一种系统的动态学习框架，通过细粒度的偏差—方差联合优化方案，保证了方差和泛化误差界的有界性，<strong class="screenshot-emphasis">能够让预估模型在最小化样本训练误差的同时最小化模型的泛化误差，提升模型的泛化性能</strong>。

大量的实验结果验证了该工作的理论结果和当前动态估计器的性能。在动态估计框架中，对目标函数中权重的搜索以及函数的搜索仍然是一个开放问题，值得进一步探索。
