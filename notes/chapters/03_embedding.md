# 03｜Embedding：编号、参数表、初始向量与上下文化表示

[返回目录](../README.md) · [上一章](02_tokenization.md) · [下一章](04_word2vec.md)

## 1. 先把四个对象分开

`猫` 是可读 token，`3` 是教学词表中的编号，`[0.4,0.9,0.6]` 可以是这个编号对应的嵌入向量，`h_t` 则可能是这个位置经过上下文网络后的表示。这四者处在不同阶段，不能全部叫作“词向量”之后就不再区分。

```mermaid
flowchart LR
    A[可读 token 猫] --> B[ID 3]
    B --> C[读取 E 的第 3 行]
    C --> D[初始 token embedding]
    D --> E[位置/片段信息与上下文网络]
    E --> F[当前上下文中的 hidden state]
```

本章的重要对象是可训练表 $E\in\mathbb R^{V_{size}\times d}$。每一行对应一个 token ID；每一列是一个可学习的特征坐标。`nn.Embedding` 接收整数索引并返回对应行，详见[Embedding API](https://docs.pytorch.org/docs/stable/generated/torch.nn.Embedding.html)。

## 2. 用一张小表手工查一次

设：

$$
E=\begin{bmatrix}
0&0&0\\
0.2&0.7&0.1\\
0.8&0.3&0.5\\
0.4&0.9&0.6
\end{bmatrix}.
$$

ID 0 为 PAD，1 为“我”，2 为“喜欢”，3 为“猫”。输入 `[1,2,3,0]` 时，输出为依次取第 1、2、3、0 行得到的 `[4,3]` 矩阵。这不是把编号 3 乘成某个值，也不是把单个整数当作连续特征送入一个任意 MLP，而是索引操作。

上面把 PAD 行写成零是教学选择；不能推断所有模型的 PAD 嵌入必为零，更不能推断加入位置编码、LayerNorm 和 Transformer 后 PAD 位置的输出仍为零。屏蔽无效位置要靠正确的 mask/损失处理。

## 3. `[B,T] → [B,T,d]` 究竟增加了什么

假设两条序列的 ID 是：

```text
[[1,2,3,0],
 [1,3,0,0]]
```

形状 `[2,4]` 表示两条样本、每条四个编号。Lookup 把**每个编号替换为长度为 3 的向量**，于是得到 `[2,4,3]`。batch 数没有增加，token 位置数也没有增加，新增的是每个 token 的特征轴。

$$
I\in\mathbb N^{B\times T},\qquad X_{b,t,:}=E_{I_{b,t},:},\qquad X\in\mathbb R^{B\times T\times d}.
$$

例如 `X[0,2,:]` 是第一条序列第三个 token 的整个向量；`X[:,:,0]` 是所有样本所有位置的第一个特征坐标。`d` 不是时间维，`T` 才是在当前表示中排列 token 位置的轴。

## 4. One-hot 乘表与直接 lookup 为什么等价

令 $o_i$ 为长度 $V_{size}$、仅第 $i$ 项为 1 的 one-hot 行向量，则：

$$
o_iE=E_{i,:}.
$$

矩阵乘法把其他行乘以 0，只保留第 $i$ 行。概念上可用 one-hot 理解；实现上无需为每个 token 建一个巨大的稀疏向量，直接索引更加自然。理解这种等价，也能解释为什么 ID 本身没有数值语义：换一套一致的编号并同步重排表的行，表示内容并不必然改变。

## 5. Embedding 怎么训练，梯度去哪里

设当前损失依赖某个 token 的嵌入 $e_i=E_{i,:}$。反向传播通过后续网络算到 $\partial\mathcal L/\partial e_i$，并把它累加到对应表行的梯度。若一个 batch 中 token $i$ 出现多次，这些位置对同一参数行的贡献会合并，而不是创建多行互不相干的参数。

$$
\frac{\partial\mathcal L}{\partial E_{i,:}}
=\sum_{(b,t):I_{b,t}=i}\frac{\partial\mathcal L}{\partial X_{b,t,:}}.
$$

这是标准 lookup 路径的梯度关系。注意权重共享、输出头绑定、权重衰减等机制也可能让某行受到其他影响，不能把“没在输入出现的行永远不会改变”当作通用定律。`padding_idx` 可让指定行不接收 lookup 的梯度，但仍需结合实际模型/优化器行为判断。

## 6. 同一个 token 在不同句子中为什么可以有不同表示

固定嵌入表时，同一 token ID 查到相同的**词表行**。但随后还可能加入不同位置/片段信息，再经过依赖上下文的网络。因此：

$$
e_{apple}=E[id(apple)]\quad\text{可以相同},
$$

$$
h_{apple}^{(A)}=F_\theta(X^{(A)})_{position_A}
\quad\text{与}\quad
h_{apple}^{(B)}=F_\theta(X^{(B)})_{position_B}
\quad\text{可以不同}.
$$

“我吃苹果”和“苹果发布手机”里，模型可能生成不同上下文化表示。这里的“苹果”在中文 BERT 中通常是两个字符 token，实际做实验要明确比较“苹”“果”哪个位置，或如何聚合两个位置，不能假装它一定是一个 token。

而且“表示不同”本身不能证明模型学到了我们期待的词义：位置、其他词、Dropout 都会带来差异。严谨的对比应固定参数、设 eval、控制位置或解释位置差异，并用多个例子检查。上下文化概念在[BERT 原论文](https://aclanthology.org/N19-1423/)中有系统体现。

## 7. BERT 的初始输入也不只是词表行

经典 BERT 对每个位置使用：

$$
x_t=E_{token}[id_t]+E_{position}[t]+E_{type}[type_t],
$$

然后经过嵌入层的归一化与 dropout 等处理。三个向量同为 $d$ 维，做逐元素相加，不会得到 $3d$ 维。`token_type_ids` 是片段编号，真正的 segment embedding 是用编号查到的向量；不要把 0/1 整数直接当成那个 $d$ 维向量。[BERT 文档](https://huggingface.co/docs/transformers/model_doc/bert)

因此说“相同 token 的输入 embedding 相同”时，要明确指原始词嵌入表的 lookup，还是包括位置与片段后整个 embedding 模块的输出。

## 8. 三个参数空间容易混

**输入 Embedding 表**负责 ID→特征。**隐藏空间表示**是每次输入计算出的中间结果。**输出分类/词表权重**把隐藏表示映射到分数。某些语言模型把输入表与输出权重绑定，共享参数；这是具体设计选择，不是因为三者天然同一物件。

余弦相似度：

$$
\cos(u,v)=\frac{u^\top v}{\|u\|_2\|v\|_2}.
$$

它测量方向接近程度，不自动等于人类语义相似度。特别是原始 BERT 的 CLS 向量并非天然就是高质量句向量检索器；Sentence-BERT 等方法专门针对句向量用途训练。[Sentence-BERT](https://arxiv.org/abs/1908.10084)

## 9. 可运行查表实验

```python
import torch

weight = torch.tensor([[0.,0.,0.], [0.2,0.7,0.1],
                       [0.8,0.3,0.5], [0.4,0.9,0.6]])
embedding = torch.nn.Embedding.from_pretrained(weight, freeze=False)
ids = torch.tensor([[1,2,3,0], [1,3,0,0]], dtype=torch.long)
x = embedding(ids)
print(ids.shape, x.shape)
print('第 0 条第 2 个 token:', x[0,2])
assert x.shape == (2,4,3)
assert torch.equal(x[0,0], x[1,0])
```

相同 ID 得到相同表行；这段没有 Transformer，所以不会产生上下文化差异。添加后续模型才会引入不同上下文的计算。

## 10. 疑问与自测

**同 token 不同上下文的变化是不是“新增时间维”？** 不是。序列轴保存位置，特征轴保存表示坐标；上下文改变的是这些坐标的数值，不必新增一个轴。

**一次推理后 Embedding 表是否记住了新句子？** 常规推理没有优化器更新，表不会因为看到句子就长期改写。会产生激活/缓存，这不是训练参数。

**自测**：`Embedding(10000,128)` 输入 shape `[8,50]`，输出和参数表分别多大？

**答案**：输出 `[8,50,128]`；参数表 `[10000,128]`。前者含 batch 与位置，后者按词表索引。把这两个 shape 混在一起，就会误以为每个句子都有一张新词表。
