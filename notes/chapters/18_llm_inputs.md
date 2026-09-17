# 18｜工程输入：Prompt、角色、上下文、Batch 与三种 Mask

[返回目录](../README.md) · [上一章](17_decoding.md) · [下一章](19_python_reading.md)

## 1. Prompt 是已经提供给生成过程的条件

Prompt 不一定只有用户最后一句话。它可能包括系统/应用指令、历史对话、当前问题、检索文档、工具结果等。对文本 decoder-only 模型，这些内容要变成模型能够处理的 token 前缀，影响条件分布 $p(next\ token\mid context)$。

Prompt engineering 在这一层并不神秘：它组织模型能读到的条件。它不是直接改权重，也不保证自然语言规则被绝对遵守。

## 2. System/User/Assistant 不是三套网络

角色标记表示消息来源与结构。Chat template 把结构化消息序列化成模型熟悉的格式；不同模型使用不同特殊 token、边界与模板，不能把教学用的 `<user>` 当作所有模型的真实编码规范。[Chat templates](https://huggingface.co/docs/transformers/chat_templating)

```mermaid
flowchart LR
    A[结构化消息与角色] --> B[Chat template]
    B --> C[序列化文本/特殊 token]
    C --> D[Tokenizer]
    D --> E[input_ids 与 mask]
    E --> F[模型继续生成 assistant 内容]
```

系统指令的优先级不单纯来自“它放得早”。角色语义、训练方式和应用规则共同影响行为；仅看位置不能解释完整指令层级，更不能因为把某句话放到开头就认为拥有强制控制权。

## 3. Context Window 与长期记忆分开

上下文窗口是当前计算可容纳/使用的序列长度范围，具体计数与模型/服务接口有关。生成过程中输入、历史以及已生成 token 都可能占用容量；某些服务还分别设置最大输入与最大输出。

若一句过去的话没有被重新放进当前输入，也没有通过其他明确通道提供，就不能期待普通 Transformer 自动从一个永久聊天档案里找到它。KV Cache 为特定前缀计算服务，长期 memory 通常需要额外存储与检索。窗口大也不保证模型均匀、准确使用其中每个位置。

## 4. Batch：并行的样本轴，不是句子拼接

两条独立评论同时处理：`input_ids:[B,T]`，Embedding 后 `[B,T,d]`。标准 Transformer batch 中各样本的 attention 不互相读取；每条都在自己的 T 轴内部计算。

这与 BERT 句子对 `[CLS] A [SEP] B [SEP]` 不同。句子对在**同一条序列**里，一般可相互注意；batch 的两行通常独立。把多个用户请求放在 batch 中，也不意味着他们自动互相看到内容。

某些 packing 实现会把多个样本拼到一条长序列，需要额外边界/attention/loss 处理，那不是普通 batch 的默认语义。

## 5. Padding 让同一批样本形状可堆叠

```text
样本 1: [CLS] 我 爱 猫 [SEP] [PAD] [PAD]
样本 2: [CLS] 这 家 店 很 好 [SEP]
```

两个样本都变成 7 个位置，方便组成规则 `[2,7]` 张量。PAD 并不是实际正文，因此要限制读取它。通常 tokenizer 给出二维 attention_mask，1 为有效位置，0 为 padding。

固定 padding 简单但可能浪费计算；动态 padding 只补到当前 batch 最长长度，通常减少填充。数据集越长短不一，差异越明显，但具体性能还受 batch 组织与实现影响。

## 6. 三种 Mask，外加一个损失屏蔽

| 名称 | 操作对象 | 目的 |
|---|---|---|
| BERT `[MASK]` token | 输入 token | 隐藏原 token，形成预测任务 |
| Causal attention mask | query-key 连接 | 当前 query 不读未来 key |
| Padding attention mask | 通常是 key 的有效性 | 不读取填充位置 |
| Loss mask / ignore_index | 输出位置的监督 | 不对某些位置计算目标损失 |

你的“causal/padding 底层同属连接限制，只是目的不同”理解正确。补充是：因果 mask 根据每个 query 的位置不同而不同；padding mask 标记哪些 key 本身无效。它们不是把某个真实 token 永久对所有人删除。

MASK token 的 attention_mask 通常仍为 1。PAD 输出也不自动为零，padding 位置的 query 可能产生非零表示；最终 pooling、loss 等都要按各自任务正确处理无效位置。[BERT 输入定义](https://huggingface.co/docs/transformers/model_doc/bert)

## 7. 两种 attention mask 怎样一起作用

设有效序列是 `A B C PAD`，下面 1 表示允许 query 读取 key：

```text
         key
         A B C PAD
query A  1 0 0 0
      B  1 1 0 0
      C  1 1 1 0
```

前面的三角结构来自因果约束，PAD 列全禁来自 padding。PAD query 本身的输出不参与本任务的有效损失/池化，不把它当有效预测位置。

在 score 上可用加性 0/负无穷表示。在 API 中可能传二维 mask，由模型内部广播并与因果约束结合；也可能要求更高维布尔/浮点 mask。不同 PyTorch 接口的 True/False 语义可能相反，写自定义 attention 前必须核对文档，不能照抄另一个接口的 mask。

## 8. 左填充、右填充为什么要关心

右填充：`A B C PAD PAD`；左填充：`PAD PAD A B C`。在不少 decoder-only 批量生成实现中，会直接读取最右位置 logits，左填充可保证最右是有效 token；右填充即使屏蔽 PAD key，最右 query 仍可能是 PAD，不能自动得到正确的“最后有效位置”预测。

这不是左填充在所有任务都最佳。BERT 常采用右填充，以便绝对位置与输入格式一致。位置 ID 与模型内部处理也影响行为。实际实现要按模型和生成接口选择，而不是背一个通用口号。[HF 生成教程](https://huggingface.co/docs/transformers/llm_tutorial)

## 9. 长上下文为什么贵，$T^2$ 又在哪

密集 self-attention 的分数关系规模为 $T\times T$，计算这些配对与聚合的部分通常约 $O(T^2d)$；Linear/FFN 还有约 $O(Td^2)$ 等项。所以不能把“整个 Transformer 所有成本都只有 $T^2$”当完整公式。

若显式存完整 attention 矩阵，内存有二次项；FlashAttention 等通过分块与融合避免把完整矩阵写入显存，显著改变内存/IO 使用，但不会把标准密集注意力所有配对的算术成本自动改成线性。[FlashAttention](https://arxiv.org/abs/2205.14135)

增量推理还有随前缀长度增长的 KV Cache。CPU 内存、GPU 显存、内存带宽、模型权重、激活、梯度和优化器状态是不同资源；仅知道“有一块 GPU”不足以判断能训练多大模型。

## 10. 工程中最常见的输入对象

```text
input_ids       整数 Tensor [B,T]，回答“每个位置是谁”
token_type_ids  整数 Tensor [B,T]，回答“属于哪个片段”
attention_mask Tensor [B,T]，回答“哪些位置有效”
labels          由任务决定；分类 [B]，语言建模常 [B,T]
```

Tokenizer 不知道当前评论真实情感，因此不会自动给情感 labels。Dataset 根据标注数据添加；训练循环将特征交给模型、将标签交给损失。官方某些带任务头的模型可接受 labels 并内部计算 loss，自定义模型则要看自己的 `forward` 签名。

## 11. 自测与答案

**题 1**：把 attention_mask 的某项设 0，是否该 token 的输出一定全零？

**答**：不保证。它通常约束作为 key 被读取；query 侧、残差、位置和 FFN 仍可能产生非零输出。

**题 2**：prompt 位置不计 SFT loss，是否也应 attention_mask=0？

**答**：通常不应。回答需要读 prompt，loss 屏蔽与 attention 屏蔽职责不同。

**题 3**：batch 两行会通过 self-attention 相互传信息吗？

**答**：普通独立 batch 不会，attention 在各自样本序列内计算。句子对/packing 要另行区分。

**题 4**：有 FlashAttention 后任意长度上下文都免费了吗？

**答**：不是。它改善内存访问与存储组织，但计算和 KV 等成本仍随长度增长。
