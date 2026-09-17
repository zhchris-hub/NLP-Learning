# 02｜Tokenization：从文本到 token，再到词表编号

[返回目录](../README.md) · [上一章](01_neural_networks.md) · [下一章](03_embedding.md)

## 1. 为什么神经网络之前还要一个分词器

用户给的是字符串，模型的嵌入层需要整数索引。Tokenizer 是二者之间的编码接口：它决定怎样把字符序列划成 token、怎样把 token 变成词表编号，以及怎样添加模型需要的格式标记。它不是 BERT Encoder，也不会在每次调用时替你重新训练一个语言模型。

```mermaid
flowchart LR
    A[原始字符串] --> B[规范化与预处理]
    B --> C[切成 token]
    C --> D[按词表映射 ID]
    D --> E[特殊 token 与 padding]
    E --> F[input_ids 等模型输入]
```

这是一张概念流程图。真实快速 tokenizer 可能把多个步骤融合实现，不能据此认定每个版本内部都依次调用同一组 Python 方法。接口与返回对象可查[Tokenizer 官方文档](https://huggingface.co/docs/transformers/main_classes/tokenizer)。

## 2. token 不是“一个自然语言单词”的同义词

可以按词、字符、子词或字节组织词表。按词的优点是语义直观，缺点是新词多、词表可能很大；按字符覆盖方便，但序列可能较长；子词在两者之间折中，把常见片段复用起来。不同模型的词表和规则不一样，因此同一句话在不同 tokenizer 下可能有不同 token 数。

中文里“自然语言处理”是一个人能理解的短语，但不意味着模型一定用一个 token 表示它。我们实际看到的 BERT 中文分词结果为：

```text
我 / 正 / 在 / 学 / 习 / 自 / 然 / 语 / 言 / 处 / 理
```

这是当前文本与当前 tokenizer 的结果，不应外推成“所有中文 tokenizer 永远一字一个 token”。[BERT tokenizer 文档](https://huggingface.co/docs/transformers/model_doc/bert)描述其 WordPiece 与中文字符处理；英文片段、未知字符、数字或其他 tokenizer 的行为可能不同。

## 3. BPE：训练词表与使用词表要分开

BPE（Byte Pair Encoding，字节对编码）被用于子词分割时，一个常见教学视角是：从小单位开始，统计相邻符号对，根据频率逐步合并，并记录合并规则。注意有字符级、字节级等具体变体。

用人为构造的小语料举例：`low` 出现 5 次，`lower` 出现 2 次，`new` 出现 3 次。若从字符开始，`l o` 与 `o w` 在前两个词中各出现 7 次。存在并列频次时需要规则决定先合并哪个，不能声称算法此时只有唯一下一步。假设先合并 `l o → lo`，再合并 `lo w → low`，词表便拥有能复用的片段 `low`，而 `lower` 可以被表示为 `low + e + r`，之后还可能继续合并。

训练阶段决定词表及合并顺序；应用阶段按已有规则编码新文本，并不是每输入一句话就重算全语料频率。[Sennrich 等人的子词论文](https://aclanthology.org/P16-1162/)是这一思想在神经翻译中的经典来源。

因此“tokenizer 也是从数据里学习的”与“当前 from_pretrained 正在训练 tokenizer”不是一回事。当前代码在加载已经存在的资源。

## 4. WordPiece 与 BPE 的关系

它们都是子词技术，但不能直接画等号。常见 WordPiece 推理会尝试匹配词表中的较长子片段，非词首片段可带 `##` 这样的可读标记。BPE 则依据学到的合并规则组织分割。不同实现还有规范化、大小写、未知词处理等差异。

对我们而言，先要能解释“词表里有哪些单位、编码输出是什么”，再逐渐深入训练算法。不必为了理解 `AutoTokenizer`，马上从头实现 WordPiece。也不要假定 `##ing` 这种可读表示就是原文真的出现了两个井号。

## 5. 词表与 ID：编号没有大小意义

假设教学词表是：

| token | ID |
|---|---:|
| `[PAD]` | 0 |
| 我 | 1 |
| 喜欢 | 2 |
| 猫 | 3 |

文本“我 喜欢 猫”得到 `[1,2,3]`。`3>2` 不表示“猫比喜欢更重要”，`3-2=1` 也不是语义距离。编号只是查表索引。真正可学习的连续表示来自下一章的 Embedding 表。

Tokenizer 与模型必须匹配。若一个词表中 3 表示“猫”，另一个词表中 3 表示“汽车”，把前者生成的 ID 喂给后者模型，张量形状可能完全合法，语义却已错位。程序能运行不等于输入协议正确。

## 6. 特殊 token：有格式职责，也有自己的编号

| 标记 | 典型职责 | 不应混淆成 |
|---|---|---|
| `[UNK]` | 某些词表中的未知单位 | 所有 tokenizer 都必须依靠它 |
| `[CLS]` | BERT 输入开头的汇聚位置 | 已经算好的类别标签 |
| `[SEP]` | BERT 片段边界/结尾 | 每次都表示生成停止 |
| `[MASK]` | MLM 中隐藏部分原 token | attention_mask 的 0 |
| `[PAD]` | 为规则形状补位 | 自动保证所有输出为零 |
| BOS/EOS | 某些生成模型的起止标记 | 所有模型统一使用相同拼写 |

BERT 单输入格式是 `[CLS] A [SEP]`；句子对是 `[CLS] A [SEP] B [SEP]`。之所以通常只有一个 CLS，是因为句子对被作为一条联合输入样本：位置 0 用于整个样本的任务表示，不需要为每个片段都插一个 CLS。[BERT 原论文](https://aclanthology.org/N19-1423/)

## 7. 第一节与现在的代码为什么看起来不同

```python
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained('google-bert/bert-base-chinese')
text = '我正在学习自然语言处理'
tokens = tokenizer.tokenize(text)
inputs = tokenizer(text, return_tensors='pt')
```

`from_pretrained` 取得具体 tokenizer 对象。`.tokenize(text)` 主要返回供观察的 token 字符串列表；`tokenizer(text, ...)` 使用可调用对象接口构造模型输入，通常包括特殊 token 和编号。`return_tensors='pt'` 要求返回 PyTorch 张量值，单句的 `input_ids` 因而通常为 `[1,T]`。

变量名 `inputs`、`encoding` 都由我们取名，不决定对象的语义。`self.tokenizer` 则是把同一个 tokenizer 保存到 Dataset 的对象属性上；方法并没有因此换掉。

## 8. Padding 与 truncation 的契约

`truncation=True` 允许依据长度限制裁剪。`padding='max_length'` 要求补到给定长度。`max_length=64` 通常限制的是**包含特殊 token 的最终输入长度**，不是“64 个正文汉字再额外加 CLS/SEP”。若只写 max_length 而不开启 padding/truncation，不能想当然认为长度必为 64。

`padding=True` 通常补到当前这次批量编码中最长序列；在 Dataset 一次只处理单句时，可能不补任何 PAD。我们第一版采用固定长度，方便默认 DataLoader 堆叠；以后可以在 collator 中做动态 padding，减少不必要计算。[Padding/truncation 官方说明](https://huggingface.co/docs/transformers/pad_truncation)

PAD 的编号由 tokenizer 决定；当前 BERT 通常为 0，但它不是通用标准。`token_type_ids=0` 是片段 A，`attention_mask=0` 是不读取的填充位置，`input_ids=0` 在当前词表中是 PAD：三种 0 属于三个不同字段，不能互相替代。

## 9. 章末自测

**题 1**：11 个正文 token，加 BERT 单句标记后有多少位置？

**答**：13 个：一个 CLS、11 个正文、一个 SEP。这是我们热身文本实际得到 `[1,13]` 的原因。

**题 2**：`tokenizer.convert_ids_to_tokens(inputs['input_ids'][0].tolist())` 为什么还能看见 CLS/SEP？

**答**：完整 tokenizer 调用已经把相应编号放进 input_ids；反查词表只是把这些编号显示回 token，并没有凭空增加特殊标记。`[0]` 是取 batch 的第一条序列。

**题 3**：分词器输出 token 字符串后是否已完成语义理解？

**答**：没有。它完成编码与格式处理；当前上下文化表示由后面的神经网络计算。词表设计可能来自统计学习，但不是一次 Transformer forward。

**题 4**：出现 401 就一定要申请访问令牌吗？

**答**：不是。先核对 repo_id 拼写、模型是否存在和访问条件，再检查认证。我们碰到过 `geogle-bert` 与 `google-bert` 的拼写问题；不能看到通用认证提示就立即提交密钥。不要把真实 token 写进仓库。
