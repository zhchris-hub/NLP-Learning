# 07｜Seq2Seq：编码、解码、教师强制与固定表示瓶颈

[返回目录](../README.md) · [上一章](06_lstm_gru.md) · [下一章](08_attention_origins.md)

## 1. 从分类变成“输入序列，输出另一条序列”

分类只需要一个类别，但翻译的输出长度与输入不一定一致。Seq2Seq（Sequence-to-Sequence）让 Encoder 处理源序列，让 Decoder 在源信息与已知目标前缀的条件下生成目标序列。[Sequence to Sequence Learning](https://arxiv.org/abs/1409.3215)

以英语 `I / like / cats` 与教学中文 token `我 / 喜欢 / 猫` 为例。这里的中文分词只为讲解生成关系，不是声称中文 BERT 会把“喜欢”编码成一个 token。

$$
p(y_1,\ldots,y_M\mid x)
=\prod_{t=1}^{M}p(y_t\mid y_{<t},x).
$$

这叫条件概率的自回归分解。每一步输出依赖已知目标前缀，不需要在一开始知道所有目标 token。

## 2. 基础无 Attention 版本的连接

```mermaid
flowchart LR
    X[源 token 序列] --> E[Encoder RNN/LSTM]
    E --> C[固定维度状态]
    C --> D[Decoder RNN/LSTM]
    B[BOS 与目标前缀] --> D
    D --> P[下一 token logits]
    P --> Y[选择或监督目标]
```

用 GRU 简化，Encoder 最后隐藏状态 $h_S$ 可用于初始化 Decoder。若是 LSTM，常需要处理最终 $h_S,c_S$，不能永远只写“传一个 h”就忽略 cell。双向编码器与不同隐藏宽度之间还可能需要拼接/投影。这些是接口适配问题，不改变 Seq2Seq 的大框架。

“固定表示”指信息通过有限宽度的状态接口传递，不意味着只传一个标量，也不意味着这份向量必然完整保留每个词的细节。

## 3. Decoder 每一步实际在做什么

记 Decoder 状态为 $s_t$，上一目标 token 嵌入为 $e(y_{t-1})$，基础连接可以写为：

$$
s_t=RNN_{dec}(e(y_{t-1}),s_{t-1};\theta_{dec}),
$$

$$
z_t=W_{vocab}s_t+b,\qquad p_t=\operatorname{softmax}(z_t).
$$

这是一个示意写法，具体实现也可在每一步额外传固定上下文。$z_t$ 的宽度是目标词表大小，不是隐藏宽度。概率分布出来后，训练时用真实目标计算损失；推理时使用解码策略选 token，并作为下一步输入。

第一步上一词不存在，因此给 BOS（beginning-of-sequence）标记。BOS 本身有编号和嵌入，能提供“现在开始生成”的信号；它不是源句子的替身。

## 4. 教师强制：训练时到底输入哪些词

设真实目标为 `我 / 喜欢 / 猫 / EOS`。教师强制（Teacher Forcing）使用真实前一个目标 token，而不是模型刚预测的 token，作为后续输入：

| 解码位置 | 输入给 Decoder 的 token | 希望它预测 |
|---:|---|---|
| 0 | BOS | 我 |
| 1 | 我 | 喜欢 |
| 2 | 喜欢 | 猫 |
| 3 | 猫 | EOS |

因此输入与监督目标错开一个位置：

```text
decoder_input: BOS  我    喜欢  猫
target:        我   喜欢  猫    EOS
```

你可以看到训练时“答案也在文件中”，但当前预测不能把自己的目标 token 直接作为可读输入。RNN 天然按时间状态推进；Transformer 还要用因果 mask 限制读取未来。移位与 mask 是相互配合的两个条件。

## 5. 为什么训练输入真实前缀，而推理只能用自己的输出

推理没有真实答案可喂，所以必须把本轮生成的 token 加进前缀，再预测下一 token。一处早期错误会改变后续条件，因此训练与推理所经历的前缀分布可能不同。教师强制使监督清楚、训练更稳定，但不意味着完全解决推理误差传播。

示意推理：

```text
BOS → 模型预测“我”
BOS 我 → 预测“喜欢”
BOS 我 喜欢 → 预测“猫”
BOS 我 喜欢 猫 → 预测 EOS → 停止
```

对于 RNN Decoder，可以保留递推状态而不从 BOS 重算全部前缀；对于 Transformer Decoder 后面会介绍 KV Cache。上面的字符串写法是“条件前缀是什么”的概念展示，不等于每个架构都必须从头重复计算。

## 6. 损失如何同时训练 Encoder 与 Decoder

$$
\mathcal L=-\sum_{t\in valid}\log p_\theta(y_t\mid y_{<t},x).
$$

对 padding 的目标位置通常不计入损失。Encoder 影响 Decoder 的初始状态/上下文，Decoder 影响 logits，logits 决定损失，因此梯度可以沿连接传回 Encoder。损失在输出端定义，不意味着“只有 Decoder 是训练主阵地，Encoder 不需要学习”。

```text
Loss
← 词表头
← Decoder
← Encoder 提供的状态
← Encoder 参数
```

结构中只要存在可微的依赖路径，梯度就可以传播；若主动 detach 或冻结参数，则是另一个明确的训练选择。

## 7. 固定向量瓶颈到底在哪里

假设原文越来越长，而传给 Decoder 的状态宽度保持不变。Encoder 需要把越来越多可能相关的细节压进同样的接口；Decoder 在生成每个词时，也只能依赖它已经收到的那份信息。LSTM 改善状态更新，但没有让固定状态自动成为一份能按位置检索的原文存档。

这不意味着数学上一个实向量完全不能表示很复杂的信息，而是有限模型、数值精度、训练难度与任务需求下，这种压缩接口可能形成瓶颈。应避免绝对化成“长句一律不可能翻译”。

Attention 的思路是：把 Encoder 各位置的表示保留下来，允许 Decoder 每一步根据当前需求重新加权读取。它是改变信息访问方式，而不只是“把最终向量再做大一点”。[Bahdanau 等](https://arxiv.org/abs/1409.0473)

## 8. 与后来 Transformer 的连接

Encoder/Decoder 是功能角色，不限定底层一定是 RNN。最初我们先用循环状态讲连接，后面 Transformer 用注意力 Block 替代大部分循环运算。Teacher forcing、目标移位、条件生成与词表输出头仍然存在。

区别在于：RNN 的目标状态在时间上依赖上一个状态，所以即使教师强制提供了全部输入，隐藏状态仍逐步计算；Transformer 在因果 mask 下可在每层并行处理训练序列各位置，层之间仍顺序依赖。

## 9. 课内疑问与自测

**为什么第一步能生成“我”，输入明明只有 BOS？** 因为在 Encoder–Decoder 中，Decoder 还收到 Encoder 提供的源信息。不能只看 Decoder 的 token 输入就认为它完全没有上下文。

**EOS 是怎么来的？** 它是词表中特定的结束标记；训练目标里包含它，模型学习在合适位置给它较高概率。实际生成也可能因长度限制或外部停止条件结束。

**题 1**：目标长 4，源序列长 7，两个长度必须补成相同吗？

**答**：不必。可以分别批量 padding；交叉注意力分数对应 `[target_length, source_length]`，允许长宽不同。

**题 2**：源句 Encoder 最后状态传给 Decoder 后，会被 optimizer 立刻更新吗？

**答**：传递的是激活，不是立即修改权重；整个损失与反向传播之后，优化器才更新相应参数。

**题 3**：教师强制时模型是不是在“抄目标”？

**答**：它看到的是目标前缀，需要预测下一项；正确移位与可见性约束阻止直接读取当前答案。若移位或 mask 写错，才可能产生泄漏。
