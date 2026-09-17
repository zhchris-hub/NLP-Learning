# 附录 E｜原始论文、官方文档与读源码路线

[返回目录](../README.md)

## 1. 这套笔记的来源与边界

正文依据本会话能够核对的课程内容、你提出的疑问与当前仓库实现重新组织。它不是完整聊天记录导出，不承诺逐字恢复已不可见的历史消息。章节编号为复习版重编，知识点可以跨原课堂课次汇总。

讲解、手算数据、图解与练习为本次学习整理所作；没有把论文插图整张复制进来。数学与 API 事实的原始依据在对应章节链接，下面集中提供回查入口。图中“查询什么”等描述是帮助理解的比喻，不是声称某个真实注意力头已被证明有固定语义角色。

库文档会随版本更新。读你本地源码时，以已安装版本的签名与实际类型为准；不要为了追最新版而无故破坏已经工作的虚拟环境。可以用 `python -c "import sys,torch,transformers; print(sys.version); print(torch.__version__); print(transformers.__version__)"` 记录环境，不把文档latest当成你本机版本。

## 2. 表示与循环网络

| 原始资料 | 重点阅读问题 |
|---|---|
| [Mikolov 2013 Efficient Estimation](https://arxiv.org/abs/1301.3781) | CBOW/Skip-Gram究竟预测哪个方向 |
| [Mikolov 2013 Distributed Representations](https://arxiv.org/abs/1310.4546) | 负采样目标与词表Softmax的区别 |
| [Sennrich 2016 子词翻译](https://aclanthology.org/P16-1162/) | 词表覆盖与子词组合 |
| [Cho 2014 RNN Encoder–Decoder](https://aclanthology.org/D14-1179/) | 门控循环状态的设计与编码解码 |
| [Sutskever 2014 Seq2Seq](https://arxiv.org/abs/1409.3215) | 变长输入输出如何连接 |
| [PyTorch RNN](https://docs.pytorch.org/docs/stable/generated/torch.nn.RNN.html) | 状态、output与h_n的shape |
| [PyTorch LSTM](https://docs.pytorch.org/docs/stable/generated/torch.nn.LSTM.html) | c与h、门公式、投影/多层边界 |
| [PyTorch GRU](https://docs.pytorch.org/docs/stable/generated/torch.nn.GRU.html) | PyTorch reset位置与教材变体 |

## 3. Attention 与 Transformer

| 原始资料 | 对应本书重点 |
|---|---|
| [Bahdanau 2014 Attention](https://arxiv.org/abs/1409.0473) | 固定表示瓶颈与按需对齐 |
| [Luong 2015 Attention](https://aclanthology.org/D15-1166/) | dot/general与不同对齐方式 |
| [Attention Is All You Need](https://arxiv.org/abs/1706.03762) | QKV、缩放、多头、位置、Encoder/Decoder |
| [Transformer HTML全文](https://arxiv.org/html/1706.03762v7) | 可在线直接检索第3节结构 |
| [Deep Residual Learning](https://arxiv.org/abs/1512.03385) | 残差学习的动机 |
| [Layer Normalization](https://arxiv.org/abs/1607.06450) | 归一化统计的轴与参数 |
| [On Layer Normalization in Transformer](https://arxiv.org/abs/2002.04745) | Pre-LN/Post-LN差别 |
| [FlashAttention](https://arxiv.org/abs/2205.14135) | 内存/IO与dense计算复杂度不要混 |

阅读论文的版本可能带有修订；历史年份按经典工作的提出/发表时间理解，而非页面最近修改日期。

## 4. 预训练、生成与偏好

| 原始资料 | 重点问题 |
|---|---|
| [BERT](https://aclanthology.org/N19-1423/) | MLM、NSP、输入格式、微调 |
| [GPT 2018 生成式预训练](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf) | 生成式目标怎样服务语言理解 |
| [InstructGPT](https://arxiv.org/abs/2203.02155) | SFT、偏好数据、RM与RL |
| [DPO](https://arxiv.org/abs/2305.18290) | 相对reference的成对目标 |
| [The Curious Case of Neural Text Degeneration](https://arxiv.org/abs/1904.09751) | nucleus/top-p的动机 |
| [Sentence-BERT](https://arxiv.org/abs/1908.10084) | raw BERT表示不自动是优质检索向量 |

这组资料用于学习经典机制，不用它猜测任何商业产品在当前日期的完整模型结构、训练配方或权限设置。

## 5. Python 与 PyTorch 官方入口

[Python 3.13 类](https://docs.python.org/3.13/tutorial/classes.html)、[函数参数](https://docs.python.org/3.13/tutorial/controlflow.html)、[数据结构](https://docs.python.org/3.13/tutorial/datastructures.html)、[数据模型/特殊方法](https://docs.python.org/3.13/reference/datamodel.html)、[CSV](https://docs.python.org/3.13/library/csv.html)、[Pathlib](https://docs.python.org/3.13/library/pathlib.html)、[venv](https://docs.python.org/3.13/library/venv.html)。

[PyTorch Module](https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html)、[Linear](https://docs.pytorch.org/docs/stable/generated/torch.nn.Linear.html)、[Embedding](https://docs.pytorch.org/docs/stable/generated/torch.nn.Embedding.html)、[Dropout](https://docs.pytorch.org/docs/stable/generated/torch.nn.Dropout.html)、[DataLoader与collate](https://docs.pytorch.org/docs/stable/data.html)、[Autograd机制](https://docs.pytorch.org/docs/stable/notes/autograd.html)、[CrossEntropyLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html)、[squeeze](https://docs.pytorch.org/docs/stable/generated/torch.squeeze.html)。

文档页最值得读的是参数、输入shape、输出shape、Notes与最短example，而不是先把全部继承树读完。

## 6. Hugging Face 官方入口

[AutoClasses](https://huggingface.co/docs/transformers/model_doc/auto)、[Tokenizer/BatchEncoding](https://huggingface.co/docs/transformers/main_classes/tokenizer)、[Padding与Truncation](https://huggingface.co/docs/transformers/main/en/pad_truncation)、[BERT模型](https://huggingface.co/docs/transformers/model_doc/bert)、[ModelOutput](https://huggingface.co/docs/transformers/main_classes/output)、[中文BERT配置](https://huggingface.co/google-bert/bert-base-chinese/blob/main/config.json)、[Cache解释](https://huggingface.co/docs/transformers/cache_explanation)、[Chat Templates](https://huggingface.co/docs/transformers/chat_templating)、[Generation strategies](https://huggingface.co/docs/transformers/generation_strategies)、[Causal LM任务](https://huggingface.co/docs/transformers/tasks/language_modeling)。

不要把库的“Auto”看成魔法：它根据配置和映射加载具体类。查看 `type(tokenizer)`、`type(model)` 与函数签名，能把工厂入口接回实际实现。

## 7. 从我们仓库追到上游的阅读顺序

本书工程快照：[3014658b](https://github.com/zhchris-hub/NLP-Learning/tree/3014658b375ff05cfe714b318145e7ccf1033372)。当前相对链接则指你正在查看的分支版本，未来可能变化。

```text
自己的 train.py
→ 自己的 TextClassificationDataset.__getitem__
→ tokenizer.__call__ 所对应的具体编码接口
→ DataLoader 的默认整理行为
→ 自己的 BertClassifier.forward
→ BertModel.forward
→ BertEmbeddings / BertEncoder
→ BertLayer / BertAttention / FFN
```

先围绕具体问题追一条链，例如“labels 为什么不能直接传进去”只需看我们 forward 签名；“CLS 是怎么得到的”再深入BERT；“K/V为何能缓存”要看因果依赖，不必先读整个Hub下载系统。

[Transformers上游](https://github.com/huggingface/transformers)中，`examples/pytorch/text-classification` 提供参考工程，`src/transformers/models/bert` 提供BERT实现；路径和实现细节可能随着版本调整。对照本地 `transformers.__version__` 选tag，避免把上游main与安装版混讲。

## 8. 论文怎么读，才不会又被一堆PDF压住

第一遍回答：问题是什么、已有方案哪里不满足、作者改哪个接口、证据是什么。先用架构图与实验表建立全貌。

第二遍挑核心公式，把每个符号的shape、参数/激活身份、求和轴与损失方向标出来。看到新方法就问“它改变的是数据、模型、目标、优化还是评测”。

第三遍才追可复现性：数据预处理、split、负样本、全排序/采样评测、seed、调参预算、代码版本、硬件。不同论文数字不可脱离协议直接拼表。

现在已经有的理论骨架允许你把论文拆成“已知部件+少量新机制”。不必等所有课程完美掌握才读，也不必把看不懂整页公式视作能力否定。

## 9. 后续但尚未展开的材料

[Sentence Transformers](https://github.com/huggingface/sentence-transformers)、[PEFT](https://github.com/huggingface/peft)是后续检索与参数高效微调的上游入口。本次不把它们标成已经学完，也不创建未经你的机器验证的巨大训练任务。

本书新增的 `notes/examples` 只用于小规模计算验证；是否已运行、用了什么环境，见[验证记录](../VALIDATION.md)。
