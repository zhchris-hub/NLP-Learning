# Project 04 — LLM + RAG Capstone

> 当前状态：**架构占位，最后再做。**

这个项目用来把前面三个项目组合成一个真正可展示的系统，而不是再学一个孤立 API。

## 最终数据流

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
- 离线 evaluation
- 简单 API
- 日志与错误案例分析

这个目录现在只给接口骨架；具体选型会根据 Project 02/03 的结果决定。
