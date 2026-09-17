# 09｜Q/K/V 与缩放点积：把一个查询扩展成整张矩阵

[返回目录](../README.md) · [上一章](08_attention_origins.md) · [下一章](10_multihead.md)

> 本章专门对应你当时“单个例子能懂，一出现矩阵就完全懵”的问题。阅读顺序是：一个点积 → 一行分数 → 所有查询 → 权重 → value 聚合。矩阵只是把同样的运算组织起来，没有换一套原理。

## 1. 先看一个位置的 Q、K、V

一个输入表示 $x_i$ 可以通过三个不同投影变成：

$$
q_i=x_iW_Q,\quad k_i=x_iW_K,\quad v_i=x_iW_V.
$$

这里采用行向量，$x_i:[d]$，$W_Q,W_K:[d,d_k]$，$W_V:[d,d_v]$。Q 表达当前位置的查询特征，K 提供供别人匹配的特征，V 提供聚合时使用的内容特征。

这三个名称是功能角色，不是人类语言里的三句话。投影权重也是学习出来的，不是程序员先规定“第一维查主语、第二维查情感”。[Transformer 第 3.2 节](https://arxiv.org/html/1706.03762v7)

## 2. 一个点积到底在算什么

设 $q=[1,2]$、$k=[3,4]$，则：

$$
q\cdot k=1\times3+2\times4=11.
$$

同维特征先相乘，再求和，结果是一个标量。不同方向与大小的向量可得到不同分数，但大点积不自动等于某种预先定义的语言关系；它的有用性来自投影与任务目标共同训练。

如果有三个 key，就把同一个 q 分别与 $k_1,k_2,k_3$ 点积，得到一行三个分数。不是 q 把每个 key 改了一次，而是这一次查询获得了三个匹配结果。

## 3. 为什么 $QK^\top$ 恰好排列了所有配对

将三个 query 排成 $Q:[3,2]$，三个 key 排成 $K:[3,2]$。$K^\top:[2,3]$ 的每一列是原来的一个 key：

$$
QK^\top=
\begin{bmatrix}
q_1\cdot k_1&q_1\cdot k_2&q_1\cdot k_3\\
q_2\cdot k_1&q_2\cdot k_2&q_2\cdot k_3\\
q_3\cdot k_1&q_3\cdot k_2&q_3\cdot k_3
\end{bmatrix}.
$$

矩阵乘法的内侧维度相同才能收缩：`[查询数,特征数] @ [特征数,被读位置数]` 得到 `[查询数,被读位置数]`。**每一行是谁在查询，每一列查询谁。** 行列代表的是位置，不是隐藏特征。

K 要转置是为了把其每个位置向量排到乘法所需的列上，不是“反向看句子”、不是时间反转、也不是把 key 变成 query。

## 4. 从数值矩阵一路算到输出

人为设定：

$$
Q=K=\begin{bmatrix}1&0\\0&1\\1&1\end{bmatrix},\qquad
V=\begin{bmatrix}1&10\\2&20\\3&30\end{bmatrix}.
$$

Q 与 K 相等只是让手算简单，真实模型不要求相等。点积与缩放后：

$$
S=\frac1{\sqrt2}\begin{bmatrix}1&0&1\\0&1&1\\1&1&2\end{bmatrix}
\approx\begin{bmatrix}0.7071&0&0.7071\\0&0.7071&0.7071\\0.7071&0.7071&1.4142\end{bmatrix}.
$$

对**每一行**分别 Softmax，得到：

$$
A\approx\begin{bmatrix}
0.4011&0.1978&0.4011\\
0.1978&0.4011&0.4011\\
0.2483&0.2483&0.5035
\end{bmatrix}.
$$

第 1 行输出为：

$$
o_1=0.4011[1,10]+0.1978[2,20]+0.4011[3,30]\approx[2,20].
$$

所有行一起计算就是：

$$
O=AV\approx\begin{bmatrix}2.0000&20.0000\\2.2033&22.0334\\2.2552&22.5523\end{bmatrix}.
$$

现在每个查询位置都有一个新的 $d_v$ 维向量。注意力的输出不是 `[T,T]` 权重矩阵，权重矩阵是中间结果；真正读出结果为 `[T,d_v]`。

## 5. 完整公式与 shape 检查

$$
\operatorname{Attention}(Q,K,V)
=\operatorname{softmax}_{key}\left(\frac{QK^\top}{\sqrt{d_k}}+M\right)V.
$$

| 对象 | self-attention | cross-attention |
|---|---|---|
| Q | `[T,d_k]` | `[T_target,d_k]` |
| K | `[T,d_k]` | `[S_source,d_k]` |
| V | `[T,d_v]` | `[S_source,d_v]` |
| 分数/权重 | `[T,T]` | `[T_target,S_source]` |
| 输出 | `[T,d_v]` | `[T_target,d_v]` |

$d_k$ 控制点积维度，$d_v$ 控制被聚合内容宽度，两者数学上不必相等。矩阵化能让多次同构运算使用高效批量实现，但其意义不只是“写短公式”；它还明确了谁与谁发生关系。

## 6. 为什么除以 $\sqrt{d_k}$

在用于说明的独立、零均值、单位方差假设下，$q\cdot k=\sum_iq_ik_i$ 的方差随 $d_k$ 增长，约为 $d_k$，标准差约为 $\sqrt{d_k}$。除以它，可把这种随维度的尺度增长抵消到更稳定的数量级。[原论文缩放解释](https://arxiv.org/html/1706.03762v7)

过大的分数差异会使 Softmax 非常尖锐，部分梯度很小。缩放是数值与优化设计，不是把分数限制进 `[0,1]`；变成归一化权重的是后面的 Softmax。实际训练的 Q/K 不严格满足这些独立分布假设，因此这是动机解释，不是对所有模型激活的精确统计定律。

## 7. Mask 是在哪一步加入的

禁止读取的配对可在 Softmax 前加 $-\infty$，允许处加 0：

$$
M_{ij}=\begin{cases}0,&\text{允许 query }i\text{ 读取 key }j,\\-\infty,&\text{不允许。}\end{cases}
$$

$e^{-\infty}=0$，因而对应注意力权重为零。因果 mask 禁止 $j>i$；padding mask 禁止读取 PAD key。它们可以共同决定一个配对是否允许，而 BERT `[MASK]` 是输入中的特殊 token，机制不同。

**边界**：若某行所有 key 都被屏蔽，直接 Softmax 一整行 $-\infty$ 可能得到 NaN。实际实现要保证有效 query 有可读位置，或按框架约定处理无效 query。也不能把所有 API 的布尔 mask 语义想成相同：有些 API 中 True 表示允许，有些表示屏蔽。本文的加性矩阵约定最明确。

## 8. QK 是不是我们以前说的权重矩阵

你当时说“QK 就组成了以前的位置权重矩阵”，需要细分三层：$W_Q,W_K$ 是训练参数；$QK^\top$ 是当前输入算出的配对分数；Softmax 后的 $A$ 才是注意力系数。权重这个词在日常交流里指两种东西，是混乱来源。

**模型权重**可被优化器长期更新。**注意力权重**是当前输入与参数算出的激活，不需要通过 optimizer 单独存一张永久的“所有句子关系表”。换一句话，A 可以立刻变化，即使 W 完全没变。

## 9. PyTorch 对应代码

下面独立可运行，使用本章人为小矩阵：

```python
import math
import torch

q = torch.tensor([[1.,0.],[0.,1.],[1.,1.]])
k = q.clone()
v = torch.tensor([[1.,10.],[2.,20.],[3.,30.]])
scores = q @ k.transpose(-1,-2) / math.sqrt(q.shape[-1])
weights = torch.softmax(scores, dim=-1)
output = weights @ v
print('scores:', scores)
print('weights:', weights)
print('output:', output)
assert output.shape == (3,2)
assert torch.allclose(weights.sum(-1), torch.ones(3))
```

`@` 是矩阵乘法，`*` 常是逐元素乘；`transpose(-1,-2)` 交换最后两个轴；`dim=-1` 是沿最后一个轴归一化，即每个 query 对所有 key 的分数。加入 batch/head 轴后，这个写法仍能在最后两个维度执行配对运算。

## 10. 自测与答案

**题 1**：Q `[5,4]`，K `[7,4]`，V `[7,6]`，输出多大？

**答**：分数 `[5,7]`，输出 `[5,6]`。不是 `[7,6]`，因为需要给五个 query 各返回一个读出。

**题 2**：为何不能沿 query 轴 Softmax 后仍当同样的 attention？

**答**：那会让不同 query 对同一个 key 的系数相互归一化，改变了“每个 query 自己在所有可读 key 中分配权重”的含义。

**题 3**：把两个很大矩阵写出来，是否突然多了一种语义机制？

**答**：没有。仍是逐个 query-key 点积与加权和；矩阵把所有位置的同类计算组织起来。
