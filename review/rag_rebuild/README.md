# RAG 闭卷重建：前三关

这次加快节奏，一次性重建前三个核心模块：

```text
第 1 关：Documents -> Embeddings
第 2 关：Embeddings -> Cosine Retriever -> Top-K
第 3 关：Retriever Candidates -> Cross-Encoder Reranker
```

这里沿用原项目 `03_semantic_search_rag/` 的接口和概念，不重新换一套实现。

## 目录

```text
review/rag_rebuild/
├── README.md
├── requirements.txt
├── embed.py
├── check_embed.py
├── retrieve.py
├── check_retrieve.py
├── rerank.py
└── check_rerank.py
```

三个 `check_*.py` 都已经写好。核心实现留在对应模块的 TODO 中。

## 第一关：Embedding

目标：

```text
documents
list[dict]
↓
取 text
↓
texts
list[str]
↓
encoder.encode(...)
↓
embeddings
numpy.ndarray [N, d]
```

需要实现：

- `load_documents(path)`
- `encode_documents(model, documents)`

检查脚本不会下载 SentenceTransformer，而是用一个 Toy Encoder 验证：

- JSONL -> `list[dict]`
- 传给 encoder 的必须是 `list[str]`
- 输出必须是 `numpy.ndarray [N, d]`

运行：

```powershell
python .\review\rag_rebuild\check_embed.py
```

## 第二关：Cosine Retriever

输入：

```text
query_embedding      [d]
document_embeddings  [N, d]
```

目标：

```text
query norm                  scalar
document norms              [N]
dot products                [N]
cosine scores               [N]
top_indices                 [K]
top_scores                  [K]
```

核心 Shape：

```text
[N, d] @ [d]
→ [N]
```

需要实现：

- `cosine_search(query_embedding, document_embeddings, top_k=3)`

运行：

```powershell
python .\review\rag_rebuild\check_retrieve.py
```

## 第三关：Cross-Encoder Reranker

Retriever 已经给出候选文档位置：

```text
candidate_indices
[K]
```

Reranker 需要构造：

```text
[
    [query, document_text],
    [query, document_text],
    ...
]
```

然后：

```text
reranker.predict(pairs)
↓
scores [K]
↓
把 index 和 score 绑在一起
↓
按 score 从高到低排序
↓
reranked_indices
reranked_scores
```

需要实现：

- `rerank(query, documents, candidate_indices, reranker)`

检查脚本使用 Toy Reranker，不下载真实 Cross-Encoder。

运行：

```powershell
python .\review\rag_rebuild\check_rerank.py
```

## 这三关完成后你应该能自己讲出来

```text
Documents
↓
Sentence Embeddings [N,d]

Query
↓
Query Embedding [d]

[N,d] @ [d]
↓
Cosine Scores [N]
↓
Top-K indices

Top-K
↓
[query, document] pairs
↓
Cross-Encoder
↓
Rerank
```

先别碰 Context 和 Qwen。前三关都通过后，再一次性进入后半段。
