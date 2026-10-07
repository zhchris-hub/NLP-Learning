# Project-Driven NLP Roadmap

这份路线采用和大型系统代码学习相似的方式：**先接手工程，再沿调用链学习。**

## 当前进度

```text
Project 01 — BERT 中文文本分类        ✅ 完成
Project 02 — Semantic Search / RAG    ✅ 完成
Project 03 — LoRA / PEFT Fine-tuning ✅ 完成
Project 04 — LLM + RAG Capstone       ✅ 完成
```

> 路线中的 Project 04 对应仓库目录 `05_llm_rag_capstone/`；`01_huggingface_basics/` 是前置 warm-up。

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

## Project 03 — LoRA / PEFT Fine-tuning

目录：`04_lora_peft_finetuning/`

状态：✅ 已完成

核心链路：

```text
Base Causal LM
→ 检查 Attention 权重
→ LoraConfig
→ get_peft_model
→ 冻结 Base W，只训练 LoRA A/B
→ Instruction SFT
→ Loss / Backward / AdamW
→ 保存 Adapter
→ Base + Adapter
→ Inference
```

## Project 04 — LLM + RAG Capstone

目录：`05_llm_rag_capstone/`

状态：✅ 已完成

核心链路：

```text
Raw Documents
→ Chunking + Metadata
→ Embedding Persistence
→ Cosine Retriever
→ Optional Cross-Encoder Reranker
→ Context Builder
→ Qwen Generator
→ Answer + Sources
→ Offline Evaluation / Error Analysis
→ FastAPI
```

项目重点不是“用了多少框架”，而是每个模块都能解释、测试和替换。

## 下一阶段 — Review

项目主线完成后，进入系统复习：

```text
BERT
→ Transformer / LLM 输入输出
→ Semantic Search / RAG
→ LoRA / SFT
→ Capstone 全链路
```

复习采用主动回忆：先自己画数据流、说 shape、解释函数职责，再回看源码补漏。

## 规则

1. 不用新功能掩盖旧知识没掌握。
2. 优先主动回忆，再查 README / 源码。
3. 读源码只沿当前问题的调用链。
4. 能解释“为什么这样设计”比只记 API 更重要。
5. 工程升级等基础链路能独立复述后再继续。
