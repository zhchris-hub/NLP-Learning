# 23｜大复盘：把模型、训练、推理和代码接成一条线

[返回目录](../README.md) · [上一章](22_project02_walkthrough.md) · [公式速查](../appendices/formulas_and_shapes.md) · [误区索引](../appendices/misconceptions.md)

## 1. 不从模型名字复习，从信息流复习

所有阶段都可以问：输入是什么、输出是什么、参数在哪、损失从哪里来、谁负责调用。Embedding 回答编号如何变特征；RNN/Transformer 回答序列信息如何交互；任务头回答特征如何变分数；loss/optimizer 回答分数如何指导更新。

模型看起来复杂，通常是这些角色反复组合。它们的“具体实现”和“语义职责”要分开：Linear 既能是分类头，也能是 Q/K/V 投影；相同运算在不同位置承担不同功能。

## 2. 一条 BERT 分类完整路径

```text
字符串 text 与 int label
→ tokenizer 构造 [1,T] 编号/mask
→ Dataset 去 singleton 得 [T]，加标量 labels
→ DataLoader 取 B 条，按字段 stack
→ input_ids [B,T]
→ token/position/type embeddings [B,T,d]
→ L 个双向 Transformer Block [B,T,d]
→ raw CLS [B,d]
→ Dropout + Linear [B,C]
→ CrossEntropyLoss(logits,labels)
→ backward
→ optimizer.step
```

前半条是你已经在项目里逐步读过并实现的接口；后面 loss/update 的理论学过，但项目完整训练还需要继续实现与验证。能够解释整个路径，不意味着已经在真实数据上做完实验。

## 3. 一条 GPT 生成完整路径

```text
系统/任务说明 + 用户输入 + 历史 + 当前回答前缀
→ 模型适配的 chat template/tokenizer
→ IDs 与可见性控制
→ 因果 Transformer stack
→ 最后有效位置 hidden
→ 词表 Linear 得 logits
→ Greedy 或经过温度/过滤后 Sampling
→ 新 token ID
→ 追加输入，下一轮使用 KV Cache 等优化
→ EOS / 长度限制 / 其他停止条件
```

它同样使用 Embedding、Attention、FFN、LayerNorm 与 Linear。不同的是条件组织、可见性、训练目标和输出空间，不是多了一个独立的“理解芯片”。[Transformer](https://arxiv.org/abs/1706.03762) / [GPT 原始预训练](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf)

## 4. 五个“看起来相同，其实不同”的维度

| 名字 | 不要混淆的对象 |
|---|---|
| 权重 | 可训练模型参数 vs 当前输入的注意力系数 |
| 状态 | 当前激活 vs 永久参数 vs 缓存副本 |
| Mask | 输入替换 vs attention 连接 vs loss 位置 |
| 一步 | token 位置 vs 网络层 vs 生成轮次 vs optimizer step |
| 维度 | batch 轴 vs token 轴 vs feature 轴 vs 词表/类别轴 |

当你再次觉得公式突然不懂，优先检查是不是这五类词发生了混用。很多困惑不是数学不够，而是接口标签不明确。

## 5. RNN 到 Transformer 的改进链，不是单向淘汰榜

RNN 提供递推状态；LSTM/GRU 用门控改进更新；Seq2Seq 分开条件编码与生成；Attention 让当前状态按需读取多个源位置；Transformer 以注意力与逐位置变换组织深层序列建模。

其中有相互兼容的部分：LSTM 可加 Attention，Encoder–Decoder 可用 Transformer，Decoder-only 可把条件放进自身前缀，BERT 可换多种下游任务头。不是“后一个模型出现，前一个模型的所有原理就失效”。

多头、深度与更宽网络给了模型更多表达/优化选择，但不保证自动学到理想分工。数据质量、监督目标、评估与资源同样影响效果，不能把“数据+算法+算力”简化成无条件扩大就总会更好。

## 6. 把你问过的核心问题再连一次

“RNN 前向参数不变，是否只能推理？”→训练也先用当前参数算预测，然后更新。

“LSTM h 从 c 来，是否分开了记忆和输出？”→是功能上的更新/读出分离，但长短期不是硬性标签。

“Attention 与 LSTM 是否作用对象不同？”→一个突出改更新，一个突出改读取，可组合。

“QK 是否就是以前 score？”→配对分数骨架类似，Softmax 后才是聚合权重。

“多头为何有不同角度？”→不同投影与训练自由度，互补不保证。

“过一个 Block 就增加 token？”→不是，stack 加工表示，解码循环才追加。

“GPT 没 Encoder 怎么读源文？”→源文已在自己的 prompt 前缀里。

“KV 训练时会变，怎么推理又固定？”→固定条件下旧因果位置激活可复用，不跨权重更新乱复用。

“没有人工标签学不到意义？”→自监督目标仍可能利用语义；微调不是第一次赋予一切意义。

“Python 没有类型？”→对象有类型，名字通常不写静态声明，沿数据来源追踪。

## 7. 四种复习方式

**概念复习**：遮住公式，先解释每个模块为何存在，再对照。

**shape 复习**：给定 B=3,T=5,d=8,C=2，逐层推输出，不用全是 64/768 以免轴语义混淆。

**运行复习**：使用 notes/examples 的离线小实验，先预测结果再运行。小矩阵实验检验计算理解，不冒充训练好的语言能力。

**源码复习**：从自己的入口追到一个明确函数，记录参数、返回与调用者。对库源码先选与本机版本相符的文件，别同时打开多个版本然后混用接口。

## 8. 如何判断“我真的会了”

能说明 `__getitem__` 的调用者与返回格式，比背下整个函数更有用；能解释 `model(**batch)` 为什么因 labels 报错，比记住 ** 叫“字典展开”更扎实；能指出 `[B,T,d]` 与 `[V_size,d]` 分别是什么，比机械打印 shape 更可靠。

但是“我能解释”也不是全部。还要能修改一个条件（batch size、长度、mask、类别数）后预测哪些地方变化，并用实验验证。最后才能做更复杂的工程优化与论文复现。

## 9. 接下来的项目如何衔接

当前应先完成分类项目的单批前向、训练循环、验证、保存与两个受控实验。语义检索/RAG 再将“表示空间”用于检索，LoRA/PEFT 再研究如何只更新部分参数。这些是后续路线，不在本书中伪装成已经完成的实践。

当前 toy 数据只提供调试闭环。转向能写进简历的正式项目时，需要真实任务定义、清晰数据协议、可复现 baseline、可靠评估、失败案例与独立完成的改动，不能拿漂亮 README 代替能力证据。

## 10. 最后五道总验收题

**题 1**：从 tokenizer 输出 `[1,64]` 到 logits `[4,2]`，中间每次 shape 变化由谁造成？

**答**：Dataset squeeze 得 `[64]`；DataLoader stack 得 `[4,64]`；embedding/BERT 得 `[4,64,768]`；取 CLS 得 `[4,768]`；Linear 得 `[4,2]`。Dropout 不改 shape。

**题 2**：训练时把完整答案序列传进去，为什么不一定泄漏？

**答**：输入/目标移位与因果 mask 共同保证当前预测只读合法前缀；MLM 则通过输入扰动与选中位置监督形成另一种预测任务。

**题 3**：缓存后重复前缀的 K/V 为什么可能一致？

**答**：固定参数与位置、因果可见性让旧位置不依赖新未来 token，逐层依赖不变；缓存的是激活，参数改变后要重新考虑。

**题 4**：一个低温模型输出错误事实，先调高温度能保证修复吗？

**答**：不能。解码控制选择分布，不是事实校验器。应检查知识、任务条件与验证机制。

**题 5**：BERT 分类 forward 完成后，为什么项目仍没完成？

**答**：尚需实际运行、损失与参数更新、验证/测试、保存与复现实验。接口正确是基础，不是全部工程成果。
