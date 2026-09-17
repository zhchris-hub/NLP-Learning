# 附录 A｜公式与 Tensor Shape 速查

[返回目录](../README.md)

> 先看约定再套公式：除循环网络单样本公式外，本笔记优先把样本/位置向量按行排列。`[B,T,d]` 是形状注释，不是一个实际张量值。每个公式的详细动机、例子与限制在对应章节。

## A1. 线性代数最小工具箱

| 运算 | 条件/结果 | 在 NLP 中的用途 |
|---|---|---|
| 点积 $u^\top v$ | 两个同宽向量→标量 | 匹配分数 |
| 矩阵乘 $AB$ | `[m,k] @ [k,n] → [m,n]` | 批量投影与配对 |
| 转置 $A^\top$ | `[m,n] → [n,m]` | 调整乘法轴 |
| 逐元素乘 $u\odot v$ | 同 shape 或可广播 | 门控、mask 加权 |
| 向量相加 | 同 shape 或可广播 | 残差、嵌入叠加 |
| 拼接 Concat | 沿指定轴连接 | 多头结果合并 |
| Stack | 为同 shape 元素新增一轴 | 样本组成 batch |

矩阵乘中的内轴是求和轴，外轴保留。位置轴和特征轴不是看数值大小区分，而是看它们在接口里的意义。[完整矩阵例子](../chapters/09_qkv_matrix.md)

## A2. 基础网络与训练

$$
z=xW^\top+b,\quad
x:[B,d_{in}],\ W:[d_{out},d_{in}],\ z:[B,d_{out}].
$$

$$
\sigma(z)=\frac1{1+e^{-z}},\qquad
\operatorname{ReLU}(z)=\max(0,z).
$$

$$
p_i=\frac{e^{z_i}}{\sum_j e^{z_j}},\qquad
\mathcal L_{CE}=-\frac1B\sum_b\log p_{b,y_b}.
$$

$$
\theta_{new}=\theta_{old}-\eta\nabla_\theta\mathcal L
\quad\text{（普通 SGD 示意，不是 AdamW 的完整公式）。}
$$

PyTorch Linear 的 `.weight` 是 `[out,in]`，因此行批量输入右乘其转置。Softmax 沿类别轴归一化；模型训练损失通常直接接收 logits，而不是手工先 softmax。[第 01 章](../chapters/01_neural_networks.md)

## A3. Embedding

$$
E:[V_{size},d],\quad I:[B,T],\quad X_{b,t,:}=E_{I_{b,t},:},\quad X:[B,T,d].
$$

同一 ID 查同一行；上下文化隐藏状态由后续网络产生。One-hot 行向量满足 $o_iE=E_{i,:}$。输入序列长度不改变词表参数表的行数。[第 03 章](../chapters/03_embedding.md)

## A4. Word2Vec

$$
\bar v=\frac1{|\mathcal C|}\sum_{c\in\mathcal C}v_c\quad\text{（CBOW 的平均上下文）。}
$$

$$
p(c\mid w)=\frac{\exp(u_c^\top v_w)}{\sum_j\exp(u_j^\top v_w)}\quad\text{（Skip-Gram 完整 Softmax）。}
$$

$$
\mathcal L_{NS}=-\log\sigma(u_c^\top v_w)-\sum_{k=1}^K\log\sigma(-u_{n_k}^\top v_w).
$$

负采样是配对判别目标，这些 sigmoid 值不构成一个全词表和为 1 的分布。[第 04 章](../chapters/04_word2vec.md)

## A5. RNN / LSTM / GRU

以下循环式采用单样本列向量。

$$
h_t=\tanh(W_{xh}x_t+W_{hh}h_{t-1}+b).
$$

LSTM：令 $u_t=[h_{t-1};x_t]$。

$$
f_t=\sigma(W_fu_t+b_f),\quad i_t=\sigma(W_iu_t+b_i),\quad o_t=\sigma(W_ou_t+b_o),
$$

$$
g_t=\tanh(W_gu_t+b_g),\quad
c_t=f_t\odot c_{t-1}+i_t\odot g_t,\quad h_t=o_t\odot\tanh(c_t).
$$

GRU 的 PyTorch 风格更新：

$$
\tilde h_t=\tanh(W_{in}x_t+b_{in}+r_t\odot(W_{hn}h_{t-1}+b_{hn})),
$$

$$
h_t=(1-z_t)\odot\tilde h_t+z_t\odot h_{t-1}.
$$

有资料把 z 定义成写新状态的比例，公式系数会反过来；先看公式再认名称。[RNN](../chapters/05_rnn.md) / [LSTM-GRU](../chapters/06_lstm_gru.md)

## A6. Attention 的同一骨架

传统：

$$
e_{t,j}=score(s_t,h_j),\quad
\alpha_{t,j}=\operatorname{softmax}_{j}(e_{t,:})_j,\quad
c_t=\sum_j\alpha_{t,j}v_j.
$$

加性 score 示例：

$$
score(s,h)=v_a^\top\tanh(W_ss+W_hh+b).
$$

缩放点积：

$$
Q=XW_Q,\quad K=XW_K,\quad V=XW_V,
$$

$$
A=\operatorname{softmax}_{key}\left(\frac{QK^\top}{\sqrt{d_k}}+M\right),\quad O=AV.
$$

这里数学投影矩阵是 `[d,d_k]`，不是 PyTorch Linear 的存储 `.weight` 方向。self-attention 的分数 `[T,T]`，cross-attention 的分数 `[T_target,S_source]`；输出位置数由 Q 决定，输出内容宽度由 V 决定。[第 08](../chapters/08_attention_origins.md) / [第 09 章](../chapters/09_qkv_matrix.md)

## A7. 多头、FFN 与 LayerNorm

$$
H_r=\operatorname{Attention}(XW_Q^{(r)},XW_K^{(r)},XW_V^{(r)}),
$$

$$
\operatorname{MHA}(X)=\operatorname{Concat}(H_1,\ldots,H_h)W_O.
$$

$$
\operatorname{FFN}(x)=\phi(xW_1+b_1)W_2+b_2.
$$

$$
\operatorname{LN}(x)_j=\gamma_j\frac{x_j-\mu}{\sqrt{\sigma^2+\epsilon}}+\beta_j.
$$

常见 LayerNorm(d) 对每个位置最后 d 维计算统计。Post-LN 为 $\operatorname{LN}(x+F(x))$；Pre-LN 为 $x+F(\operatorname{LN}(x))$。两种结构不是同一顺序。[第 10](../chapters/10_multihead.md) / [第 11 章](../chapters/11_transformer_block.md)

## A8. 序列目标与偏好目标

$$
p(y\mid x)=\prod_t p(y_t\mid x,y_{<t}).
$$

$$
\mathcal L_{MLM}=-\sum_{t\in\mathcal M}\log p(x_t\mid\tilde x),\quad
\mathcal L_{CLM}=-\sum_t\log p(x_t\mid x_{<t}).
$$

$$
\mathcal L_{RM}=-\log\sigma(r(x,y_w)-r(x,y_l)).
$$

$$
\mathcal L_{DPO}=-\log\sigma\left(\beta\left[
\log\frac{\pi_\theta(y_w\mid x)}{\pi_{ref}(y_w\mid x)}-
\log\frac{\pi_\theta(y_l\mid x)}{\pi_{ref}(y_l\mid x)}\right]\right).
$$

$y_w$、$y_l$ 是同一 prompt 的偏好与非偏好回答；DPO 关注相对参考策略的差距，不保证每个单独绝对概率按口号单调变化。[BERT](../chapters/14_bert.md) / [GPT](../chapters/15_gpt.md) / [后训练](../chapters/16_post_training.md)

## A9. 解码与缓存

$$
p_i(\tau_{temp})=\frac{\exp(z_i/\tau_{temp})}{\sum_j\exp(z_j/\tau_{temp})},\quad \tau_{temp}>0.
$$

Greedy 是 argmax；Sampling 是按分布抽样；Top-k/Top-p 先过滤候选。普通单序列每步最终只选一个 token。

$$
\text{KV bytes}\approx2LBTh_{kv}d_{head}s_{dtype}.
$$

这里只估 K/V 激活缓存，不包括总显存。因果旧前缀复用要求权重、位置、前缀与执行条件一致。[缓存](../chapters/13_kv_cache.md) / [解码](../chapters/17_decoding.md)

## A10. 当前分类项目所有关键 shape

| 对象 | 单样本/单次 | batch |
|---|---|---|
| 原始文本 | str | list[str] 或样本列表 |
| tokenizer Tensor 编号 | `[1,T]` | `[B,T]` |
| Dataset 返回编号 | `[T]` | 由 DataLoader 组成 `[B,T]` |
| Dataset labels | `[]` 标量 | `[B]` |
| BERT hidden | `[1,T,d]` | `[B,T,d]` |
| CLS | `[1,d]` | `[B,d]` |
| 分类 logits | `[1,C]` | `[B,C]` |
| 预测类别 | `[1]` | `[B]` |
| 分类损失 mean | 标量 | 标量 |

最容易犯的错：保留每样本的 `[1,T]` 后再 stack 得 `[B,1,T]`；标签写成 `[1]` 后 stack 得 `[B,1]`；把 `labels` 一起 `**batch` 传给不接受它的自定义 forward。[项目精读](../chapters/22_project02_walkthrough.md)
