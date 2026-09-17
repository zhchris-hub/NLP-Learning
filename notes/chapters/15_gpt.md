# 15｜GPT：没有 Encoder，为什么仍能理解上下文

[返回目录](../README.md) · [上一章](14_bert.md) · [下一章](16_post_training.md)

## 1. 先修正一个让我们反复卡住的类比

“Encoder 理解、Decoder 生成”是某种系统分工，不是能力禁令。Decoder-only 的每层也在将上下文变成有用表示，然后词表头才做生成预测。GPT 不需要外接 BERT 才能读懂 prompt。

经典 GPT 路线使用因果 Transformer 语言建模：训练它根据左侧前缀预测下一个 token。原始 GPT 论文题目本身就是通过生成式预训练改善语言理解，而非“生成与理解互斥”。[Improving Language Understanding by Generative Pre-Training](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf)

## 2. 两种系统的输入位置不同

### Encoder–Decoder 翻译

```text
源侧：I like cats → Encoder → H_source
目标侧：BOS / 已有中文前缀 → Decoder
Decoder cross-attention 读取 H_source
```

### Decoder-only 条件生成

```text
把下面英文翻译成中文：I like cats
答案：
```

这一整段已知内容都进入同一条前缀序列。最后位置的 causal self-attention 能读取之前的英文、任务描述和格式标记，所以不必“跨到另一条 Encoder 序列”取源信息。

**原来经 cross-attention 读取的那份条件文本，现在作为 token 前缀就在 self-attention 可读取的范围内。** 这里“在序列里”指输入组织改变，不是把 BERT 的隐藏向量自动拼进来了。

## 3. 一条因果序列如何产生理解性的特征

早期 prompt 位置只能读其左侧与自身；更后的位置可以读到更完整的 prompt。经过多层加工，回答开始处的表示就能结合问题、背景和历史。理解所需的信息不要求每个早期 token 都提前拥有右侧上下文；关键在于用于输出预测的后部位置能读取完整的已知条件。

但这不说明 decoder-only 与双向编码器/Encoder–Decoder 在所有任务上完全等价。它们对信息流、序列长度、表示用途和训练方式有不同取舍。不能从“能工作”进一步推断某种架构永远最优。

## 4. GPT 的三个词分别说什么

**Generative**：模型用于建立生成分布，能逐步输出 token。

**Pre-trained**：在具体使用/下游适配之前，已经在大规模数据与通用目标上进行过参数学习。

**Transformer**：采用相关注意力 Block 架构。

`Pre-trained` 是训练历史，不是每个模型文件里必须有一个叫 pretraining 的层；`from_pretrained()` 则是软件接口，用于加载已经存在的权重/资源。二者关联但层次不同。

## 5. 预训练目标其实非常具体

对一段 token 序列 $x_1,\ldots,x_T$：

$$
p_\theta(x_1,\ldots,x_T)=\prod_{t=1}^{T}p_\theta(x_t\mid x_{<t}),
$$

$$
\mathcal L_{CLM}=-\sum_{t\in valid}\log p_\theta(x_t\mid x_{<t}).
$$

原文自身提供下一 token 目标，所以常称自监督语言建模。它不需要为每句话额外人工标注“语法正确/错误”，但仍有精确监督信号。

这种训练会促使模型利用对预测有用的语法、语义、事实关联与任务模式；训练目标不是直接把“理解”写成一个数，也不保证模型因此总能给出真实正确的回答。

## 6. 为什么训练可并行算多个位置

教学序列：`BOS 我 喜欢 猫 EOS`，构造：

```text
输入：BOS 我 喜欢 猫
标签：我 喜欢 猫 EOS
```

一层因果 self-attention 使输入位置 i 只读 $j\le i$，因此一次前向可得到四个位置各自的预测分布。每个位置都在做“根据它的前缀预测下一 token”，而不是四个位置都在读完整答案。

许多 Hugging Face causal LM 会在传入 `labels=input_ids` 后于模型内部完成 shift；手写损失时则常由你自己 shift。不能两边同时移位，否则目标会错开两格。必须核对具体接口与版本。[语言建模任务文档](https://huggingface.co/docs/transformers/tasks/language_modeling)

## 7. 为什么推理还是一个 token 接一个 token

训练可以预先拿到所有真实前缀 token。推理时第一个新 token 是采样/选择后的结果，还不存在于当前输入中；第二个预测依赖它，因此通常要等它被选出并追加后才能进行。

```mermaid
flowchart LR
    A[已有 prompt] --> B[完整因果 Transformer]
    B --> C[最后位置词表分布]
    C --> D[选出一个新 token]
    D --> E[追加到前缀]
    E --> B
```

KV Cache 优化重复计算，不改变这个基本条件关系。推测解码等高级方法可改变执行组织，但不是当前基础实现的默认前提。

## 8. “适合统一大规模预训练”到底是什么意思

很多任务可以序列化为“任务描述+输入+答案”，都使用下一 token 目标，例如翻译、摘要、问答、代码补全。这让一个统一的词表输出头与因果训练流程承载不同文本任务，不必为每种任务都单独设计一个分类头。

这是一种工程与建模便利，不意味着只要堆文本就必定形成高质量助手。数据覆盖、示范格式、优化、后训练与评估仍重要；分类、检索等任务也可能更适合不同结构。

## 9. BERT 与 GPT 的训练区别该怎么记

| 问题 | 经典 BERT MLM | 经典 GPT CLM |
|---|---|---|
| 可读上下文 | 扰动输入中的左右侧 | 当前输入位置及左侧 |
| 监督目标 | 被选中位置的原 token | 下一 token |
| 典型推理用途 | 表示、分类、填空 | 自回归生成及条件任务 |
| 是否能学语义 | 可以 | 可以 |
| 是否必须外接另一个才理解 | 不需要 | 不需要 |

不要记成“BERT 负责理解，GPT 完全不理解，只接 BERT 的结果”。可以设计 Encoder–Decoder 组合，但那属于明确的另一个系统，并非标准 GPT 的必需管线。

## 10. Prompt 中的学习与参数训练不同

给模型几个示例，它可能在当前上下文中遵循模式，通常叫 in-context learning。普通推理中没有 backward/optimizer step，因此这不是同一意义的参数微调。

上下文示例影响当前激活与下一个 token 分布；微调影响参数，进而影响之后其他输入的计算。一个例子用完从上下文移除后不再可读，与已经固化到模型参数中的统计规律不同。这和“KV Cache 不是长期记忆”是同一条边界。

## 11. 自测与答案

**题 1**：GPT 输入只有 BOS 时，能知道用户刚才的中文问题吗？

**答**：若问题根本未通过输入或其他明确通道提供，就不能期待它凭空知道。实际对话系统会将问题与相关历史构造成当前前缀。

**题 2**：GPT 没有 cross-attention，怎么利用英语原文翻译？

**答**：把原文和任务描述放在前缀，回答位置通过 causal self-attention 读取它们。

**题 3**：预训练结束后，模型名字里的 pretrained 就表示不能再训练了吗？

**答**：不表示。可以继续预训练、监督微调或偏好优化，pretrained 描述先前训练起点。

**题 4**：训练并行计算 T 个位置，是否意味着推理每轮也独立生成 T 个正确 token？

**答**：不是。训练的已知真实前缀与推理的未知生成前缀条件不同，不能把并行 loss 计算误当成默认多 token 独立生成。
