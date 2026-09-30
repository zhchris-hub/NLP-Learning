# Project 04 — LLM + RAG Capstone

> 当前状态：**下一主线，准备开工。**

这个项目用来把前面三个项目组合成一个真正可展示的系统，而不是再学一个孤立 API。

## 已有能力来源

```text
Project 01
BERT Fine-tuning / 基础训练闭环

Project 02
Embedding / Retriever / Cross-Encoder Reranker / RAG

Project 03
LoRA / PEFT SFT / Adapter 保存与重载
```

## 目标数据流

```text
User Query
↓
Retriever
↓
Top-K
↓
Optional Reranker
↓
Context Builder
↓
Generator / LoRA Adapter
↓
Answer
↓
Evaluation
```

## 最终希望具备

- 文档 ingest / chunk
- embedding + vector retrieval
- reranker
- generator
- 可替换 prompt
- 可选 LoRA Adapter
- 离线 evaluation
- 简单 API
- 日志与错误案例分析

开始时仍然遵循“先最小闭环，再工程升级”的原则，不一次引入全部组件。
