---
title: "最优预算分配：拉格朗日在线求解"
date: 2025-03-10
weight: 1
tags: ["Budget Allocation", "ROI", "Lagrangian Duality"]
categories: ["Optimization"]
summary: "总预算和 ROI 约束下的在线预算分配。"
---

## 1. 预算分配背景

设总预算为 $B$，离散时间段个数为 $T$。预算的平均消耗，是给每个时段分配$\frac{B}{T}$. 最优预算消耗，是给每个时段分配一个预算值 $b_t$，使在该预算分配下收益最大化，其中，这里的收益可能是点击数、转化数、LTV、GMV等。在最大化的过程中同样需要满足一定的约束，如：ROI约束、获客成本约束等。

## 2. $T$ 个时段内的预算分配
### 2.1 问题定义
在时间段个数 $T$ 下，预算分配问题定义为
$$
\begin{aligned}
\max_{b_t}\quad
&\sum_{t=1}^{T}\operatorname{Profit}(b_t)\\
\text{s.t.}\quad
&b_t\ge 0,\qquad t=1,2,\ldots,T,\\
&\sum_{t=1}^{T}b_t\le B,\\
&\frac{\sum_{t=1}^{T}\operatorname{Profit}(b_t)}
{\sum_{t=1}^{T}\operatorname{Cost}(b_t)}\ge \operatorname{ROI}.
\end{aligned}
$$

其中，$b_t$ 表示第 $t$ 个时段的预算，$\operatorname{Profit}(b_t)$ 表示该预算对应的收益，$\operatorname{Cost}(b_t)$ 表示对应的成本。

### 2.2 等价问题变换
将上述最大化问题转换为最小化问题：
$$
\begin{aligned}
\min_{b_t}\quad
&-\sum_{t=1}^{T}\operatorname{Profit}(b_t)\\
\text{s.t.}\quad
&-b_t\le 0,\qquad t=1,2,\ldots,T,\\
&\sum_{t=1}^{T}b_t-B\le 0,\\
&\sum_{t=1}^{T}
\left[\operatorname{ROI}\cdot b_t-
\operatorname{Profit}(b_t)\right]\le 0.
\end{aligned}
$$

### 2.3 拉格朗日对偶求解
为约束引入拉格朗日乘子 $\alpha_t$、$\beta$ 和 $r$，得到拉格朗日函数
$$
\begin{aligned}
L(\mathbf b,\boldsymbol\alpha,\beta,r)
=-\sum_{t=1}^{T}\operatorname{Profit}(b_t)
+\sum_{t=1}^{T}\alpha_t(-b_t)+\beta\left(\sum_{t=1}^{T}b_t-B\right)+r\left(
\sum_{t=1}^{T}
\left[\operatorname{ROI}\cdot b_t-
\operatorname{Profit}(b_t)\right]
\right).
\end{aligned}
$$
其中$
\mathbf b=(b_1,\ldots,b_T),
\qquad
\boldsymbol\alpha=(\alpha_1,\ldots,\alpha_T),
\qquad
\beta\in\mathbb R,
\qquad
r\in\mathbb R.$

原问题对应的表达式写为
$$
\theta_p(\mathbf b)
=\max_{\alpha_j\ge0,\,\beta\ge0,\,r\ge0}
L(\mathbf b,\boldsymbol\alpha,\beta,r).
$$
给定 $\mathbf b$：如果 $\mathbf b$ 违反约束条件，则有
$$
\theta_p(\mathbf b)=+\infty.
$$
如果 $\mathbf b$ 满足原始问题的约束条件，则有
$$
\theta_p(\mathbf b)
=-\sum_{t=1}^{T}\operatorname{Profit}(b_t).
$$
因此，最优问题可以转化为如下拉格朗日对偶问题：
$$
\min_{\mathbf b}\theta_p(\mathbf b)
=\min_{\mathbf b}
\max_{\alpha_j\ge0,\,\beta\ge0,\,r\ge0}
L(\mathbf b,\boldsymbol\alpha,\beta,r).
$$

## 2.4 对偶问题分解
由于约束不等式都是线性的，并且 $\operatorname{Profit}(b_t)$ 是凸函数，可推导最优 KKT 条件。根据互补松弛条件，有
$$
\alpha_t(-b_t)=0.
$$
因此，上式可以转化为
$$
\begin{aligned}
\max_{\beta\ge0,\,r\ge0}
\min_{\mathbf b}
\Bigg[-\sum_{t=1}^{T}\operatorname{Profit}(b_t)
+\beta\left(\sum_{t=1}^{T}b_t-B\right)+r\left(
\sum_{t=1}^{T}
\left[\operatorname{ROI}\cdot b_t-
\operatorname{Profit}(b_t)\right]
\right)
\Bigg].
\end{aligned}
$$
整理后得到
$$
\max_{\beta\ge0,\,r\ge0}
\min_{\mathbf b}
\left[
\sum_{t=1}^{T}
\left[(\beta+r\operatorname{ROI})b_t
-(1+r)\operatorname{Profit}(b_t)\right]
-\beta B
\right].
$$
进一步可以按时段分解为
$$
\max_{\beta\ge0,\,r\ge0}
\sum_{t=1}^{T}
\min_{b_t}
\left[(\beta+r\operatorname{ROI})b_t
-(1+r)\operatorname{Profit}(b_t)
-\beta\frac{B}{T}
\right].
$$

## 3. Batch 迭代学习
通常将一批时间段的数据划分成多个 batch，将对偶问题放到每个 batch 中进行求解。

基本流程为：
1. 给定初始参数 $r_0$ 和 $\beta_0$。
2. 利用前面若干个 batch 学习 $r$ 和 $\beta$。
3. 将学习得到的 $r$ 和 $\beta$ 应用到下一个 batch 中，求解该 batch 的预算分配。
4. 按 batch 循环迭代学习 $r$、$\beta$ 和预算 $b_t$。

算法流程可以写成：
```text
for t in range(T):
    for i in range(100):
        更新 r 和 beta
    根据 r 和 beta 求解 b_t
```

在每个 batch 中，根据当前的对偶变量求解预算，再用新的预算结果继续更新对偶变量，形成循环迭代过程。
