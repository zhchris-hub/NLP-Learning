# 11｜Transformer Block：位置、Attention、FFN、残差与 LayerNorm

[返回目录](../README.md) · [上一章](10_multihead.md) · [下一章](12_encoder_decoder.md)

## 1. Block 到底是什么

Block 就是一个反复堆叠的网络模块。它内部有若干子层，但“一个 Block”不是一个词，不是一个生成步骤，也不是把整句话变成一个标量。标准 Encoder Block 在本章的接口为：

$$
X:[B,T,d]\quad\longrightarrow\quad Y:[B,T,d].
$$

输入和输出 shape 相同，数值与特征含义已被加工。像对一张表执行一轮复杂变换，行列数没变，不代表数据没变。堆 12 个 Block 仍是同一批 T 个位置不断加工，不会变成 T+12 个 token。

原始 Transformer 示例使用 6 层 Encoder 与 6 层 Decoder；我们中文 BERT-base 检查点用 12 个 Encoder 层。课上画 `Block 1 → ... → Block 12` 是具体配置示例，不是 Transformer 的固定层数。[Transformer](https://arxiv.org/abs/1706.03762) / [BERT 中文配置](https://huggingface.co/google-bert/bert-base-chinese/blob/main/config.json)

## 2. 为什么需要位置信息

没有位置机制的全连接 self-attention，对输入位置的重排具有相应的置换等变结构：重排输入，也会相应重排输出。仅靠词表 lookup 与这种注意力，难以把同一组词的不同顺序作为明确的位置信号处理。

经典方案给输入加位置向量：

$$
X_t=E[id_t]+P_t.
$$

原始 Transformer 使用正弦/余弦：

$$
P_{pos,2i}=\sin\left(pos/10000^{2i/d}\right),\quad
P_{pos,2i+1}=\cos\left(pos/10000^{2i/d}\right).
$$

每个位置得到 d 维向量，与 token embedding 逐元素相加，宽度仍为 d。BERT 使用可学习绝对位置表。其他模型可能用相对位置或旋转位置机制；不是所有 Transformer 都把位置向量直接加到 embedding 上。本章先牢固掌握经典加法方案，不把后续变体混进同一张公式。

## 3. 一个 Encoder Block 的完整主线

用原始 Post-LN 形式、为清晰省略 Dropout：

$$
U=\operatorname{LN}(X+\operatorname{MHA}(X)),
$$

$$
Y=\operatorname{LN}(U+\operatorname{FFN}(U)).
$$

```mermaid
flowchart TD
    X[输入 X: B,T,d] --> A[Multi-Head Self-Attention]
    X --> S1[相加]
    A --> S1
    S1 --> N1[LayerNorm]
    N1 --> U[中间表示 U]
    U --> F[逐位置 FFN]
    U --> S2[相加]
    F --> S2
    S2 --> N2[LayerNorm]
    N2 --> Y[输出 Y: B,T,d]
```

每个 Add 的两侧 shape 必须可相加。我们特意让注意力输出投影回 d，并让 FFN 最后也回到 d，就是为了维持统一的 Block 接口。

## 4. Attention 与 FFN 在加工什么

Attention 让一个位置读取其他位置的表示，属于跨位置的信息交换。FFN 对每个位置的特征做非线性变换，通常不直接沿 T 轴混合不同位置。

$$
\operatorname{FFN}(x)=\phi(xW_1+b_1)W_2+b_2.
$$

例如 `d=768,d_ff=3072`：`[B,T,768] → [B,T,3072] → [B,T,768]`。中间变宽，最后回到 d；T 不变。各位置使用同一套该层 FFN 参数，但不同层一般各有一套。BERT 常用 GELU，原始 Transformer 用 ReLU，不能把一种激活当所有模型统一规范。

这里再次出现了你熟悉的 ANN：FFN 就是小型逐位置前馈网络。一个完整 Transformer 的能力不是只有 Attention，也依靠特征变换、位置机制及训练目标。

## 5. 残差连接：为什么要 $X+F(X)$

没有残差时模块需直接输出最终表示；有残差时可以学习相对输入的修正 $F(X)$。若在某阶段某子层没有学到有用变换，让 $F(X)$ 较小就能接近保留输入，而不必让复杂网络从头学一个恒等映射。

$$
Y=X+F(X),\quad
\frac{\partial Y}{\partial X}=I+\frac{\partial F}{\partial X}.
$$

这个直接路径有助于深层优化，但不是保证梯度绝不消失/爆炸。更重要的是，你曾问“每一步是否都保留了原本 x”：残差保留的是**当前子层的输入**，不是每一步都拿最初词嵌入重新加一次。第 2 个子层加的是 U，不是最初 X。[残差网络原论文](https://arxiv.org/abs/1512.03385)

## 6. 残差不等于原始信息永久无损保存

相加后还可能经过 LayerNorm、非线性、更多相加。不同分量可能抵消，后续层也可能改变表示。`X+F(X)` 提供信息/梯度路径，不是给原始 X 建立一个只读备份文件。

当你看 Post-LN 的 $\operatorname{LN}(X+F(X))$ 时，前述导数还要再乘 LayerNorm 的 Jacobian，不能把完整子层梯度直接写成 $I+F'$。这是把局部残差直觉推广到完整结构时必须保留的边界。

## 7. LayerNorm 究竟沿哪个轴计算

对一个位置的 d 维向量 $x$：

$$
\mu=\frac1d\sum_{j=1}^dx_j,\quad
\sigma^2=\frac1d\sum_{j=1}^d(x_j-\mu)^2,
$$

$$
\operatorname{LN}(x)_j=
\gamma_j\frac{x_j-\mu}{\sqrt{\sigma^2+\epsilon}}+\beta_j.
$$

在常见 `LayerNorm(d)` 和输入 `[B,T,d]` 下，对每个样本每个位置沿最后 d 维单独算均值/方差，不把整个 batch 的所有句子混起来，也不把所有 token 的值混成同一组统计。[LayerNorm 论文](https://arxiv.org/abs/1607.06450)

$\epsilon$ 防止除零或极小分母导致数值问题；$\gamma,\beta$ 常为可学习的缩放和平移参数。LayerNorm 不是 Softmax：输出可以负、也不要求相加为 1。

## 8. 手算 LayerNorm

令 $x=[1,2,3]$，先忽略很小的 $\epsilon$，并令 $\gamma=1,\beta=0$。均值为 2，方差为 $2/3$，标准化后约为：

$$
[-1.2247,0,1.2247].
$$

同一个 batch 里另一个 token 的向量有自己的均值方差。加上可学习 $\gamma,\beta$ 后，最终输出不必保持均值 0、方差 1。LayerNorm 并没有把“语义变成相同”，它改变数值分布的处理方式，后续仍有可学习表示。

## 9. Pre-LN 与 Post-LN 不要混图

Post-LN：$U=\operatorname{LN}(X+F(X))$。

Pre-LN：$U=X+F(\operatorname{LN}(X))$。

二者归一化位置不同，梯度路径与训练行为也不同。许多后续模型使用 Pre-LN 或其他归一化变体，但不能把它们的公式替换进原始 BERT 图而不说明。[On Layer Normalization in Transformer](https://arxiv.org/abs/2002.04745)

本书提到“现代变体”只是建立识别能力，不要求此时记完所有架构。阅读一个具体模型，先确认 norm 位置、norm 类型和 FFN 激活，再跟踪 shape。

## 10. 从一个 token 向量到整批矩阵

单个位置是 `[d]`，一句话是 `[T,d]`，batch 是 `[B,T,d]`。当我们说“输入 x 经过一个 Block 还是向量吗”，答案要看你说的是哪个尺度：一个位置仍得到一个 d 维表示，整句话仍是一张 T×d 表，整批仍是三维张量。没有必要把整批矩阵强行叫成一个词向量。

Block 的价值是形成可堆叠的统一接口：每层读取并加工上一层表示，让复杂关系逐层组合。它不保证越深越好，深度、数据、优化和任务必须一起考虑。

## 11. 自测与答案

**题 1**：`X:[4,64,768]`，过 12 个 Encoder Block 后是不是 `[4,76,768]`？

**答**：不是，标准 Block 不增加 token，仍是 `[4,64,768]`。

**题 2**：FFN 内部变成 3072 维，是否表示序列有 3072 个词？

**答**：不是，变的是特征轴。序列轴仍为 64。

**题 3**：LayerNorm 和 Softmax 都叫归一化，能替代吗？

**答**：不能。它们计算形式、轴语义、输出约束和用途不同。

**题 4**：第二个残差应该加原始 Embedding 吗？

**答**：在这里不是，应该加当前 FFN 的输入 U。每条 shortcut 对应自己的子层输入。
