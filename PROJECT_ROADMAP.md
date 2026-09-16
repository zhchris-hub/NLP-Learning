# Project-Driven NLP Roadmap

这份路线采用和大型系统代码学习相似的方式：**先接手工程，再沿调用链学习。**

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

目标：从 tokenizer、Dataset、DataLoader 一路写到 BERT Fine-tuning 和评估。

上游参考：
- Hugging Face Transformers 官方仓库
- `examples/pytorch/text-classification/`

我们不会直接复制官方大脚本，而是保留它的核心数据流，逐步拆开。

## Project 02 — Semantic Search / RAG

目录：`03_semantic_search_rag/`

目标：文档 → Embedding → 向量检索 → Top-K → RAG context。

上游参考：
- Hugging Face `sentence-transformers`
- `examples/sentence_transformer/`

第一版先用 NumPy 做 brute-force cosine search，再引入向量索引和 reranker。

## Project 03 — LoRA / PEFT Fine-tuning

目录：`04_lora_peft_finetuning/`

目标：理解参数高效微调，而不是只会调用 `get_peft_model()`。

上游参考：
- Hugging Face `peft`
- `examples/causal_language_modeling/`

先观察可训练参数，再跑最小 LoRA SFT，最后比较全量参数与 LoRA 参数规模。

## Project 04 — LLM + RAG Capstone

目录：`05_llm_rag_capstone/`

目标：把前面三个项目组合成一个可展示的系统：检索、可选 rerank、生成、评估、API。

这个项目不追求“套框架越多越好”，而是要求每个模块都能解释和替换。

## 规则

1. **不要同时做多个项目。** 当前只做 Project 01。
2. 不直接复制完整答案到 TODO；先自己实现，再 Review。
3. 每个项目先学最小闭环，再做工程升级。
4. 读源码只沿当前问题的调用链，不漫游整个仓库。
5. 每次 push 后，可以让 ChatGPT 直接看 commit / diff 做 Review。
