---
title: "UniMixer：TokenMixer/Attention/FM之间的联系"
draft: true
date: 2026-05-02
weight: 5
tags: ["Recommendation Systems", "Rank Model", "UniMixer", "Scaling Laws", "Feature Interaction"]
categories: ["Architecture"]
summary: "TokenMixer/Attention/FM三种主流scaling交互方式的区别和联系"
---

当前精排模型scaling主要沿三条路线扩展：
- **基于Attention框架**：用 token-specific 的 Q/K/V 投影学习动态交互，如HiFormer、OneTrans等。
- **基于TokenMixer框架**：用规则化重排实现高效的跨 token 交叉，如RankMixer、TokenMixer-Large等。
- **基于FM框架**：显式构造二阶交互，再通过堆叠与压缩扩展高阶能力，如Wukong、Kunlun等。

## 1. 

### 1.1 
