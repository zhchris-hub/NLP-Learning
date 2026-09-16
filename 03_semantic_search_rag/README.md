# Project 02 — Semantic Search / RAG

> 当前状态：**已准备，暂不开工。先完成 Project 01。**

## 目标

```text
Documents
↓
Sentence Embedding
↓
Vector Matrix
↓
Query Embedding
↓
Cosine Similarity
↓
Top-K Chunks
↓
RAG Context
```

第一版故意不用向量数据库：先用 NumPy brute-force，把检索本质看清楚；之后再升级 FAISS / reranker。

## Upstream

主要参考 Hugging Face `sentence-transformers` 官方仓库及 `examples/sentence_transformer/`。

## Milestones

1. 实现 document embedding
2. 实现 cosine search
3. query -> Top-K 文档
4. 把 Top-K 拼成 RAG context
5. 加入 Cross-Encoder reranker
6. 再接生成模型

这里的 TODO 等 Project 01 完成后再做。
