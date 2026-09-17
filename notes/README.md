# 浩的 NLP 学习笔记｜从 Embedding 到 Transformer，再到真实代码

**按知识重编的完整复习版 · 2026-09-18**

这里把我们项目开始前的 NLP 理论，以及已经走到的 HF/PyTorch 工程入口，整理成可以反复阅读的教材。不是只列知识点，也不是聊天逐字复制：每章先讲“为什么需要”，再给数据流、公式、具体例子、课内疑问与带答案自测。代码章节按**调用者 → 输入类型 → 返回格式 → shape → 下一位使用者**来读。

**内容导航：24 章正文 · 5 份专题附录 · 56 条疑问辨析 · 36 道综合自测（另有各章自测）· 9 张原创 SVG 图解 · 5 个离线实验与运行器。** 章节内还配有 Mermaid 流程图和可渲染公式。

[图解画廊](figures/README.md) · [公式与 shape](appendices/formulas_and_shapes.md) · [疑问索引](appendices/misconceptions.md) · [术语表](appendices/glossary.md) · [综合自测](appendices/exercises.md) · [离线实验](examples/README.md) · [原始资料](appendices/sources_and_reading.md) · [验证记录](VALIDATION.md)

## 先知道这套笔记的边界

章节编号是复习版编号，不强行对应早期调整过的 Lesson 数。内容依据当前可核对的对话与仓库重建，不承诺逐字恢复全部历史消息。教学数字、示意图和小实验都会标明是构造例子，不当作真实预训练模型结果。

我们已经讲过许多训练原理，但**当前 BERT 分类项目尚未完成完整训练与验证**。工程章节依据仓库快照 `3014658b375ff05cfe714b318145e7ccf1033372`，区分“已讲”“已实现”“已运行验证”，不会把后续 RAG/LoRA 骨架写成已经学完的经历。

## 第一部分｜数据、表示与神经网络

| 章 | 阅读入口 | 核心问题 |
|---|---|---|
| 00 | [总地图与统一符号](chapters/00_map_and_notation.md) | 参数、激活、位置轴、训练步怎么分 |
| 01 | [神经网络与训练](chapters/01_neural_networks.md) | Linear、Softmax、CE、backward与step |
| 02 | [Tokenization / BPE / WordPiece](chapters/02_tokenization.md) | 文本怎么变token与编号，特殊标记做什么 |
| 03 | [Embedding](chapters/03_embedding.md) | `[B,T]→[B,T,d]`，静态表与上下文化状态 |
| 04 | [Word2Vec](chapters/04_word2vec.md) | CBOW、Skip-Gram、两张表与负采样 |

## 第二部分｜循环状态与按需读取

| 章 | 阅读入口 | 核心问题 |
|---|---|---|
| 05 | [RNN](chapters/05_rnn.md) | 同一套参数怎样重复使用，BPTT为何困难 |
| 06 | [LSTM / GRU](chapters/06_lstm_gru.md) | c与h、保留/写入/输出、门的身份 |
| 07 | [Seq2Seq](chapters/07_seq2seq.md) | 编码解码、BOS/EOS、教师强制与移位 |
| 08 | [传统 Attention](chapters/08_attention_origins.md) | 改善状态更新与开放读取通道的区别 |

## 第三部分｜把 Transformer 真正拆开

| 章 | 阅读入口 | 核心问题 |
|---|---|---|
| 09 | [Q/K/V 与矩阵运算](chapters/09_qkv_matrix.md) | 从一个点积到整张权重矩阵的完整手算 |
| 10 | [Multi-Head Attention](chapters/10_multihead.md) | 不同投影为什么可能形成不同视角 |
| 11 | [Transformer Block](chapters/11_transformer_block.md) | 位置、FFN、残差、LayerNorm与shape |
| 12 | [Encoder–Decoder 与生成](chapters/12_encoder_decoder.md) | Cross-Attention、词表头、Block≠生成一步 |
| 13 | [KV Cache](chapters/13_kv_cache.md) | 因果旧前缀为何能复用，旧Q为何通常不存 |

## 第四部分｜BERT、GPT、后训练与生成策略

| 章 | 阅读入口 | 核心问题 |
|---|---|---|
| 14 | [BERT](chapters/14_bert.md) | CLS/SEP/片段、MLM、自监督与微调 |
| 15 | [GPT](chapters/15_gpt.md) | 没有Encoder怎样读上下文，pretrained是什么 |
| 16 | [从Base到助手](chapters/16_post_training.md) | SFT/指令微调、RM/RLHF、DPO边界 |
| 17 | [解码策略](chapters/17_decoding.md) | 概率抽一个、Greedy、温度、Top-k/Top-p |
| 18 | [LLM工程输入](chapters/18_llm_inputs.md) | Prompt、角色、上下文、Batch与四种Mask |

## 第五部分｜回到你正在写的代码

| 章 | 阅读入口 | 核心问题 |
|---|---|---|
| 19 | [Python读代码手册](chapters/19_python_reading.md) | 类型、dict、self、kwargs、切片、with、iter |
| 20 | [PyTorch工程桥梁](chapters/20_pytorch_engineering.md) | Tensor、Module、DataLoader、模式与梯度 |
| 21 | [Hugging Face入门复盘](chapters/21_huggingface.md) | from_pretrained、tokenize/call、BatchEncoding、输出 |
| 22 | [当前分类项目精读](chapters/22_project02_walkthrough.md) | CSV→Dataset→Batch→CLS→分类头的接口合同 |
| 23 | [端到端大复盘](chapters/23_end_to_end_review.md) | 把模型、训练、推理和代码放回同一条链 |

## 一眼看懂你当前工程的全链路

![当前分类项目数据流与监督分流](figures/09_project_pipeline.svg)

图的最后一段表示学习目标，不冒充已经跑完的 BERT 训练日志。

## 三条使用路线

**从头复习**：00→01→02→03→04→05→06→07→08→09→10→11→12→13→14→15→16→17→18，最后用23串联。

**写项目时查**：先读22的上下游合同，语法看19，Tensor/梯度看20，库对象看21；遇到不懂的模型模块再回到09—14。不会一个API不必整条路线重学。

**考自己是否真懂**：先做综合自测，不展开答案；再看56条疑问辨析。对做错题写一句“我混淆了哪两个对象”，比重新抄一遍长段定义更有效。

## 公式、图像和本地阅读

GitHub Markdown 页面可阅读正文、`$$...$$` 公式与 Mermaid 代码块渲染；在本地纯文本编辑器中会看到源码，这是正常现象。SVG图可以单独用浏览器打开；不同本地Markdown预览器对数学与Mermaid的支持可能不同。图像全部在仓库内，不依赖外部图片链接，也不附带字体文件。

本地查看直接打开本目录的 README.md；不要用 Raw 页面判断公式是否正常排版。也可以直接打开[图解画廊](figures/README.md)，先看图再读对应章节。

## 运行离线小实验

已有可用 PyTorch 环境下，在仓库根目录运行：

```powershell
python notes/examples/run_all.py
```

它只用构造小张量验证计算、形状与缓存等关系，不下载 BERT，不改你的项目代码，不进行真实任务训练。具体测试范围与限制见验证记录。

## 阅读时始终保留的四个区分

**模型参数不等于当前激活；Attention系数不等于参数矩阵；网络深度不等于生成长度；代码存在不等于项目训练完成。**

笔记会把早期教学类比的适用条件写清楚：LSTM不是无限记忆、残差不是永久原文档案、多头不保证互补、DPO不保证每条样本的绝对概率单调变化。理解边界不是推翻前面的直觉，而是把直觉变成可以读论文、写代码的精确知识。
