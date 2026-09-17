# 06｜LSTM 与 GRU：把写入、保留和读出拆开理解

[返回目录](../README.md) · [上一章](05_rnn.md) · [下一章](07_seq2seq.md)

## 1. 为什么在 RNN 后面还要学习门控

普通 RNN 将旧状态和新输入一起映射到新状态。你可以把它理解成“每来一个词，就对手中摘要重新加工一次”。模型可能难以学会哪些信息应长期保留、哪些应立即覆盖。

LSTM（Long Short-Term Memory）没有增加一个不会出错的数据库，而是改变状态更新结构：显式保留 cell state $c_t$，通过门控制保留和写入，再用 output gate 控制当下输出的 hidden state $h_t$。GRU（Gated Recurrent Unit）进一步合并状态和门控，保留一个主要状态 $h_t$。[LSTM](https://docs.pytorch.org/docs/stable/generated/torch.nn.LSTM.html) / [GRU](https://docs.pytorch.org/docs/stable/generated/torch.nn.GRU.html)

## 2. 先回答当时最卡住的问题：$c_t$ 和 $h_t$ 是什么关系

在常见的无 peephole LSTM 中：

$$
h_t=o_t\odot\tanh(c_t).
$$

因此不是“两份无关记忆”。$c_t$ 是经过门控维护的内部状态；$h_t$ 是从当前 $c_t$ 经过有界变换和输出门得到的当下表示。$\odot$ 表示逐元素乘，不是矩阵乘法。

如果 $c_t,o_t$ 都是 $d_h$ 维，$h_t$ 仍是 $d_h$ 维。输出门不是选出一个完整向量后把其他维度删除，而是对每个坐标作连续缩放。

“长期记忆”和“短期记忆”是方便入门的类比，不是严格时间分类：$c_t$ 可能迅速遗忘，$h_t$ 也能携带长距离信息。真正的机制差异是**状态更新通道与输出通道的分离**。

## 3. 一步 LSTM 的完整公式

采用列向量写法，令 $u_t=[h_{t-1};x_t]$ 为拼接向量：

$$
\begin{aligned}
f_t&=\sigma(W_fu_t+b_f),\\
i_t&=\sigma(W_iu_t+b_i),\\
g_t&=\tanh(W_gu_t+b_g),\\
o_t&=\sigma(W_ou_t+b_o),\\
c_t&=f_t\odot c_{t-1}+i_t\odot g_t,\\
h_t&=o_t\odot\tanh(c_t).
\end{aligned}
$$

$f$ 为 forget gate，$i$ 为 input gate，$g$ 为 candidate state，$o$ 为 output gate。符号 $g_t$ 也常写成 $\tilde c_t$。各门与候选状态通常都为 $d_h$ 维；$W_f$ 等的列数是 $d_h+d_{in}$。

这里的 $f_t,i_t,o_t$ 是当前输入计算出的**激活值**，不是固定可训练参数。可训练的是生成它们的 $W_f,W_i,W_o$ 等。你可以说“门这个模块有参数”，但不能说“门值本身是永久参数”。

```mermaid
flowchart TD
    X[xt 与 h前一时刻] --> F[forget gate f]
    X --> I[input gate i]
    X --> G[candidate g]
    X --> O[output gate o]
    C0[旧 cell state] --> M1[逐元素相乘]
    F --> M1
    I --> M2[逐元素相乘]
    G --> M2
    M1 --> ADD[相加得到新 c]
    M2 --> ADD
    ADD --> NEXT[传给下一时刻的 c]
    ADD --> T[tanh]
    T --> M3[逐元素相乘]
    O --> M3
    M3 --> H[新 hidden state h]
```

## 4. 每个门的职责，用极端值最容易看清

**Forget gate**：若某维 $f_t\approx1$，旧 cell 的该维直接保留较多；若 $f_t\approx0$，该通路的旧值被大幅抑制。

**Input gate**：若某维 $i_t\approx0$，候选值即使很大，也难写入；若 $i_t\approx1$，允许写入较多。$g_t$ 回答“准备写什么”，$i_t$ 回答“让它写多少”。

**Output gate**：当 $o_t\approx0$ 时，$c_t$ 可以继续保留信息，但对应 hidden 输出很小。**不输出不等于从 cell 中删除。** 这是 $c_t,h_t$ 分开最有价值的直觉。

门一般为连续值，不是人工 if 判断。训练通过整体损失学习门值应随输入怎样变化，并不需要给每个时间位置人工标“现在遗忘”“现在记住”。

## 5. 手算两维 cell 与输出

设 $c_{t-1}=[2,-1]$，$f_t=[0.9,0.2]$，$i_t=[0.1,0.8]$，$g_t=[0.5,0.75]$，$o_t=[0.8,0.3]$。则：

$$
f_t\odot c_{t-1}=[1.8,-0.2],\qquad i_t\odot g_t=[0.05,0.6],
$$

$$
c_t=[1.85,0.4],\qquad h_t=[0.8\tanh(1.85),0.3\tanh(0.4)]\approx[0.761,0.114].
$$

观察第二维：cell 是 0.4，hidden 只有约 0.114。输出门只让其中一部分进入输出，并没有把 cell 改成 0.114。下一时刻接收到的仍有完整的 $c_t$，另有 $h_t$ 参与新门的计算。

这些门值人为给定，只用于说明计算。真实门值要由 $x_t,h_{t-1}$ 和参数算出。

## 6. 为什么加法通路有利于梯度

若只看直接 cell→cell 通路，并暂时固定其他依赖，局部导数为：

$$
\left.\frac{\partial c_t}{\partial c_{t-1}}\right|_{direct}=\operatorname{diag}(f_t).
$$

当相关维度的遗忘门接近 1，这条直接通路可以比反复经过 tanh 和循环线性映射更容易保留信号。但完整导数还包含门经 $h_{t-1}$ 等带来的间接路径，所以不能把整体反向传播简化成“永远只乘遗忘门”。

LSTM **缓解**长距离依赖和梯度问题，不保证完全消除梯度消失、不保证无限记忆。比如连续 100 步每次仅乘 0.9，直接通路就约为 $0.9^{100}\approx2.66\times10^{-5}$。结构提供了更适合学习保留的路径，但仍需要模型学出合适的门值。

## 7. $h_t$ 接下来给谁

可以给下一时刻的门计算，可以给更高一层循环网络，也可以给任务输出头。语言建模时还要用词表头从 $h_t$ 算 logits；句子分类可取最后状态。`h_t` 本身不是某个 token ID，也不必就是最终任务输出。

多层 LSTM 通常每层有自己的 $h,c$。时间方向共享该层参数，层之间通常独立。PyTorch 在 `batch_first=True` 下的序列 output 常是 `[B,T,d_h]`，而 `h_n,c_n` 为 `[layers*directions,B,d_h]`。有投影 LSTM 时 $h$ 和 $c$ 的最后宽度还可能不同，当前基础课先采用无投影版本。

## 8. GRU：一个主要状态，两类门

GRU 没有独立的 cell state $c_t$。以 PyTorch 的常见实现约定写：

$$
\begin{aligned}
r_t&=\sigma(W_{ir}x_t+b_{ir}+W_{hr}h_{t-1}+b_{hr}),\\
z_t&=\sigma(W_{iz}x_t+b_{iz}+W_{hz}h_{t-1}+b_{hz}),\\
\tilde h_t&=\tanh(W_{in}x_t+b_{in}+r_t\odot(W_{hn}h_{t-1}+b_{hn})),\\
h_t&=(1-z_t)\odot\tilde h_t+z_t\odot h_{t-1}.
\end{aligned}
$$

$r_t$ 是 reset gate：影响构造候选状态时如何使用过去；$z_t$ 是 update gate：在此约定下决定保留多少旧状态。$z_t=1$ 时保留旧状态，$z_t=0$ 时采用候选状态。

**重要版本边界**：有教材把 $z_t$ 定义成“写新状态的比例”，于是公式中两个系数互换；也有公式把 reset 门放在循环线性变换之前。不要只比较符号名字，要看具体公式。PyTorch 文档明确说明其候选状态实现与部分原始形式的差异。[GRU 文档](https://docs.pytorch.org/docs/stable/generated/torch.nn.GRU.html)

## 9. RNN、LSTM、GRU 比较的正确维度

| 方面 | 普通 RNN | LSTM | GRU |
|---|---|---|---|
| 主要状态 | $h$ | $h,c$ | $h$ |
| 显式门控 | 无 | 遗忘、写入、输出 | 重置、更新 |
| 状态保留路径 | 每次非线性重算 | cell 的加法更新 | 新旧状态插值 |
| 时间依赖 | 串行 | 串行 | 串行 |
| 参数共享 | 同层沿时间共享 | 同左 | 同左 |

在相同输入/隐藏宽度的常见无投影配置下，LSTM 的四组仿射计算通常比 GRU 的三组参数更多。但速度、效果受实现与任务影响，不能用“LSTM 一定最强”“GRU 永远更快”代替实验。

## 10. 为什么这与 Attention 不是替代同一个零件

LSTM/GRU 主要改进“每步怎么维护状态”；Attention 主要让当前计算“还能从哪些位置读取信息”。一种改变写入与更新策略，另一种开放并选择读取路径。可以把 LSTM 和 Attention 同时放进 Seq2Seq，它们解决的并非完全相同的问题。

你当时总结“短期输出与长期管理分开了”抓到了结构核心；需要保留的限定是：这是功能分工类比，不是严格的两种时间长度内存。

## 11. 自测与答案

**题 1**：$f=1,i=0,o=0$ 时，这一步会怎样？

**答**：$c_t=c_{t-1}$，$h_t=0$。状态可以保留但当下不输出；下一个时间步仍能通过 cell 通路继续保留它。

**题 2**：$o_t$ 是训练前固定写死的“输出开关”吗？

**答**：不是。它由当前输入与先前状态通过可训练映射计算，是逐样本、逐时间步变化的激活。

**题 3**：GRU 只有一个状态，是否根本不能保留长期信息？

**答**：不是。更新门也提供新旧状态混合与保留通路。状态数量与可学习的时间依赖能力不能简单等同。

**题 4**：知道 $c_t$ 就能唯一得到 $h_t$ 吗？

**答**：还需要输出门 $o_t$；同一 cell 配不同输出门会得到不同 hidden。反过来，仅凭 hidden 一般也不能无损恢复 cell。
