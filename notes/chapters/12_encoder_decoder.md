# 12｜完整 Transformer：Encoder、Decoder 与生成轮次

[返回目录](../README.md) · [上一章](11_transformer_block.md) · [下一章](13_kv_cache.md)

## 1. 先把两个轴画开：网络深度与生成时间

网络深度是 `Block 1 → Block 2 → ... → Block L`。生成时间是 `预测 y1 → 追加 y1 → 预测 y2 → ...`。它们不是同一个循环。**一个 Decoder Block 不会自动在句子末尾添加一个 token；当前前缀通常先经过整个 Decoder stack，再由输出头与解码策略决定下一 token。**

```mermaid
flowchart TD
    P[当前目标前缀] --> B1[Decoder Block 1]
    B1 --> B2[Decoder Block 2]
    B2 --> BL[其余 Block 到 L]
    BL --> H[最后有效位置表示]
    H --> LM[词表 Linear]
    LM --> S[解码策略选一个 token]
    S --> AP[把 token 加入前缀]
    AP --> P
```

图中每一轮复用同一组训练好的网络参数，不是每生成一个 token 就再新增一层网络。[原始 Transformer](https://arxiv.org/abs/1706.03762)

## 2. Encoder 输出的到底是什么

源输入 `I / like / cats` 经过 source embedding、位置机制和 L 个 Encoder Block，输出：

$$
H_{src}\in\mathbb R^{B\times S\times d}.
$$

它保存每个源位置的上下文化表示，不是只保留最后一个位置，也不是英语已被直接转换成了中文词。这个 memory 会被 Decoder 的 cross-attention 读取。

Encoder 通常只需对当前固定源序列算一次。Decoder 生成不同目标词时可以多次访问同一份源 memory，而不是每次重新把原文翻译一遍。

## 3. 一个经典 Decoder Block 有三类子层

先做 masked self-attention：目标当前位置只读目标前缀；再做 cross-attention：目标表示向源 memory 查询；最后做 FFN。各子层配合残差与归一化。

省略 dropout、用 Post-LN 示意：

$$
U=\operatorname{LN}(Y+\operatorname{MaskedMHA}(Y)),
$$

$$
R=\operatorname{LN}(U+\operatorname{CrossMHA}(Q\leftarrow U,K/V\leftarrow H_{src})),
$$

$$
Z=\operatorname{LN}(R+\operatorname{FFN}(R)).
$$

输入 Y 的 `[B,T,d]` 到输出 Z 仍为 `[B,T,d]`。源长度 S 与目标长度 T 可不同。

## 4. Cross-Attention 中 Q/K/V 来自哪里

$$
Q=UW_Q,
\quad K=H_{src}W_K,
\quad V=H_{src}W_V.
$$

Q 的 query 位置数是 T，K/V 的源位置数是 S，注意力分数为 `[B,h,T,S]`。聚合后仍为目标每个 query 产生表示，所以输出目标长度仍是 T。

这里的 $W_Q,W_K,W_V$ 是该层 cross-attention 自己的参数，不是直接复用 Encoder self-attention 的投影。不同 Decoder 层通常也各有自己的投影，因此“同一个 Encoder 输出”不意味着“所有层 K/V 数值都一样”。

## 5. 第一次目标只有 BOS，self-attention 就完全没作用吗

当目标仅一个有效位置，普通单头 softmax 在唯一可读 key 上的权重确实是 1，没有多位置选择。但仍会做 value 投影、输出投影、残差和后续变换，BOS/位置也提供开始信号，不能说该模块“什么都没干”。

第一目标词强烈依赖源信息是合理直觉：仅靠 BOS 无法区分到底在翻译哪句源文。Cross-attention 为此提供源信息通道。但“无目标历史”不等于“整个 Decoder 没有任何上下文”，因为 Encoder memory 就是额外上下文。

## 6. 最终隐藏状态怎样变成 token 分数

对最后 Decoder 输出 $Z:[B,T,d]$，词表头为一个 Linear。若取最后有效位置 $z:[B,d]$，用参数 $W_{vocab}:[V_{size},d]$：

$$
\ell=zW_{vocab}^{\top}+b:[B,V_{size}].
$$

每个候选 token 对应一个输出单元和一行权重。它把隐藏表示中的 d 个特征加权成一个分数。这个操作正是你最初学的全连接层，只是输出维度从二分类的 2 换成词表大小。

Softmax 把 logits 变成分布，解码策略再选 token ID，最后通过 tokenizer 的解码映射得到可读文本。隐藏向量不会神奇地“变成文字”；中间有明确定义的线性打分、选择和编号转换。

## 7. 为什么训练时常得到 `[B,T,V_size]`

训练有整条右移目标输入，可以把所有目标位置输出都接词表头，各位置都预测下一 token，得到 `[B,T,V_size]`。对每个位置与真实下一 token 比较，忽略 padding 后求和或平均损失。

推理时同一轮虽然可以算整个前缀表示，但通常只用最后有效位置预测要追加的一个 token。**“一次 forward 有多个位置输出”与“一次生成选择一个新 token”完全兼容。**

```text
训练输入: BOS 我 喜欢 猫
监督目标: 我 喜欢 猫 EOS

位置 0 表示 → “我”的预测分布
位置 1 表示 → “喜欢”的预测分布
位置 2 表示 → “猫”的预测分布
位置 3 表示 → EOS 的预测分布
```

## 8. 为什么训练必须防止未来泄漏

若位置 0 可读输入后面的“我”，它就可能直接得到目标答案；这不是学会根据前缀预测。Causal mask 让位置 i 只能读取输入位置 $j\le i$，配合输入/标签移位，保证当前目标不可直接偷看。

这里允许读对角线即“读自己”是合理的：输入位置 i 放的是已知前一个 token，监督目标是下一个 token。不要把“不能看未来”误写成所有情况下都禁止对角线。

Encoder 对整句已知源文做双向读取不构成目标未来泄漏，因为源序列本来就已知。Decoder 是否使用 causal mask，要看它是否进行标准自回归预测，而不是单凭名字判断所有调用模式。

## 9. 推理前缀没有未来，为什么仍常保留因果 mask

假设本轮前缀为 `BOS 我 喜欢`。最后位置确实没有更后面的有效 token，但前缀中早期位置相对自身仍有后续位置。如果重算整个前缀却去掉 mask，早期位置会看见原本不能看的内容；高层再读这些早期表示，数据依赖就与训练/缓存版本不同。

若采用 KV Cache、这一步只计算一个最新 query，缓存中的历史均为它可读的过去/当前位置，常可以不另外屏蔽时间上的未来；但 padding、批量位置和多 token chunk 仍可能需要 mask。下一章会把这个条件讲透。[HF Cache 解释](https://huggingface.co/docs/transformers/cache_explanation)

## 10. 原始 Decoder 与 GPT Decoder 的输入不同

经典 Encoder–Decoder 中源文独立给 Encoder；Decoder 的 token 侧起初可只有 BOS，然后读源 memory。GPT 的 decoder-only 模型通常把任务说明、源文、历史和回答开头都序列化进自己的输入前缀，于是能通过 causal self-attention 直接读取这些已知内容。

因此“把 Encoder 和 cross-attention 删掉后怎么办”必须连同输入组织一起讨论。GPT 不是只剩一个 BOS 却仍被期待凭空知道原文；它用不同输入组织承担条件建模。标准 GPT 路线也不要求先运行一个 BERT 再把输出送进去。

## 11. 自测与答案

**题 1**：6 层 Decoder、目标前缀 10 个 token，一轮后会变成 16 个 token 吗？

**答**：不会。stack 输出通常仍对应 10 个位置；输出头与解码策略选择一个新 token 后，外部生成循环才把前缀变成 11 个。

**题 2**：交叉注意力 score 为 `[4,12,8,13]`，8 和 13 分别是什么？

**答**：8 是目标 query 位置数，13 是源 key/value 位置数。它们不需要相等。

**题 3**：损失定义在 Decoder 词表头，Encoder 能训练吗？

**答**：可以，源 memory 影响输出，梯度沿 cross-attention 回传，除非人为冻结或切断图。

**题 4**：LM Head 与你当前 `Linear(768,2)` 的根本区别是什么？

**答**：都是线性打分，主要输出类别空间不同：前者是词表 token，后者是情感类别。训练目标与调用方式也由任务决定。
