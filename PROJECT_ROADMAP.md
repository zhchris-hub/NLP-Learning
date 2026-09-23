# Project-Driven NLP Roadmap

这份路线采用和大型系统代码学习相似的方式：**先接手工程，再沿调用链学习。**

## 当前进度

```text
Project 01 — BERT 中文文本分类        ✅ 完成
Project 02 — Semantic Search / RAG    ✅ 完成
Project 03 — LoRA / PEFT Fine-tuning  ← 当前
Project 04 — LLM + RAG Capstone       ⏳ 后续
```

## 总体循环

```text
拿到 Starter
    ↓
先看 README / 架构 / 数据流
    ↓
运行或命中第一个 TODO
    ↓
自己实现
    ↓
报错 / 不懂 → 追源码或补理论
    ↓
commit + push
    ↓
Code Review
    ↓
继续下一个 TODO
```

## Project 01 — BERT 中文文本分类

目录：`02_bert_text_classification/`

状态：✅ 已完成

核心链路：

```text
CSV
→ Dataset / DataLoader
→ Tokenizer
→ BERT
→ Pooling
→ Linear Classifier
→ Loss / Backward / Optimizer
→ Evaluation
```

## Project 02 — Semantic Search / RAG

目录：`03_semantic_search_rag/`

状态：✅ 已完成

核心链路：

```text
Documents
→ Sentence Embedding
→ Cosine Retriever
→ Cross-Encoder Reranker
→ Final Context
→ messages / Chat Template
→ Qwen Generator
→ Answer
```

第一版故意没有引入 FAISS、向量数据库或大型 RAG 框架，目的是先看清底层机制。

## Project 03 — LoRA / PEFT Fine-tuning

目录：`04_lora_peft_finetuning/`

状态：← 当前项目

目标：理解参数高效微调，而不是只会调用 `get_peft_model()`。

核心计划：

```text
Base Causal LM
↓
查看总参数 / 可训练参数
↓
LoraConfig
↓
get_peft_model
↓
再次查看可训练参数
↓
最小 SFT
↓
保存 Adapter
↓
重新加载 Adapter 推理
```

上游参考：
- Hugging Face `peft`
- `examples/causal_language_modeling/`

## Project 04 — LLM + RAG Capstone

目录：`05_llm_rag_capstone/`

状态：⏳ 后续

目标：把前面项目组合成一个可展示系统：检索、可选 rerank、生成、评估、API。

这个项目不追求“套框架越多越好”，而是要求每个模块都能解释和替换。

## 规则

1. **不要同时做多个项目。** 当前只做 Project 03。
2. 不直接复制完整答案到 TODO；先自己实现，再 Review。
3. 每个项目先学最小闭环，再做工程升级。
4. 读源码只沿当前问题的调用链，不漫游整个仓库。
5. 每次 push 后，可以让 ChatGPT 直接看 commit / diff 做 Review。
