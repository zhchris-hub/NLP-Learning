# Project 02 — Semantic Search / RAG

> 状态：✅ 已完成  
> 目标：不用现成 RAG 框架，亲手走通 **Embedding → Retriever → Reranker → Context → Chat Template → Generator** 的完整链路。

## 1. 最终系统

```text
documents.jsonl
      ↓
SentenceTransformer
      ↓
Document Embeddings [N, d]
      ↓
                         Query
                           ↓
                  Query Embedding [d]
                           ↓
                 Cosine Retriever
                           ↓
                    Top-5 Candidates
                           ↓
               Cross-Encoder Reranker
                           ↓
                     Final Top-3
                           ↓
                    build_context()
                           ↓
                      Context: str
                           ↓
                    build_messages()
                           ↓
                    messages: list[dict]
                           ↓
                 apply_chat_template()
                           ↓
                      chat_text: str
                           ↓
                       Tokenizer
                           ↓
                  input_ids [1, T]
                           ↓
                Qwen2.5-1.5B-Instruct
                           ↓
                       generate()
                           ↓
                      Answer: str
```

本项目重点不是追求生产级效果，而是把 RAG 每一层到底在做什么拆开理解。

---

## 2. 文件职责

```text
03_semantic_search_rag/
├── README.md
├── requirements.txt
├── embed.py       # 文档读取 + Sentence Embedding
├── retrieve.py    # NumPy 余弦相似度检索
├── rerank.py      # Cross-Encoder 候选重排
├── rag.py         # 完整 RAG 主链路
└── data/
    └── documents.jsonl
```

复习建议：

```text
embed.py
  ↓
retrieve.py
  ↓
rerank.py
  ↓
rag.py
```

---

## 3. Embedding：文本变成语义向量

当前 Retriever Encoder：

```text
sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
```

`encode_documents()` 完成：

```text
documents: list[dict]
↓
取 document["text"]
↓
texts: list[str]
↓
SentenceTransformer.encode()
↓
document_embeddings: numpy.ndarray [N, d]
```

当前 toy 数据有 8 篇文档，实际得到：

```text
[8, 384]
```

含义：

- `8`：8 篇文档
- `384`：每篇文档的 sentence embedding 维度

Query 同样被编码成：

```text
query_embedding [384]
```

---

## 4. Retriever：为什么可以做 Semantic Search

Retriever 使用余弦相似度：

```text
cos(q, d) = (q · d) / (||q|| ||d||)
```

核心 shape：

```text
document_embeddings [N, d]
query_embedding      [d]

[N, d] @ [d]
    ↓
   [N]
```

因此一次矩阵乘法就能得到 Query 与 N 篇文档的点积。

再除以 Query 和各文档的向量长度，得到：

```text
scores [N]
```

最后按分数从大到小取得 Top-K。

### index / id / rank 不要混

例如：

```text
rank  = 1
index = 3
id    = 4
```

分别表示：

- `rank`：这次搜索排第几
- `index`：`documents` 列表和 embedding matrix 中的位置
- `document["id"]`：原始文档自己携带的编号

---

## 5. Bi-Encoder Retriever 的限制

Retriever 属于 Bi-Encoder / Dual-Encoder 思路：

```text
Query
↓
Encoder
↓
q [d]

Document
↓
Encoder
↓
d [d]

q 与 d
↓
cosine similarity
```

可以粗略写成：

```text
score_bi(q, d) = cosine(f(q), g(d))
```

它快，是因为 Document Embedding 可以提前离线计算。

但它有一个重要限制：

> Document 在生成固定 embedding 时，并不知道以后用户会问什么。

所以同一篇文档无论遇到什么 Query，通常都用同一个固定向量表示。最后相关性还被压缩为“两个固定向量之间的简单几何关系”。

这很适合大规模召回，但不一定适合最精细的排序。

---

## 6. Cross-Encoder Reranker：为什么排序通常更精细

当前 Reranker：

```text
cross-encoder/mmarco-mMiniLMv2-L12-H384-v1
```

Cross-Encoder 与 Bi-Encoder 最大的区别：

### Bi-Encoder

```text
Query    → 独立编码 → q
Document → 独立编码 → d
                     ↓
                   cosine
```

### Cross-Encoder

```text
[Query, Document]
        ↓
同一个 Transformer
        ↓
Query token 与 Document token 直接交互
        ↓
relevance score
```

Cross-Encoder 的输入概念上类似：

```text
[CLS]
query tokens
[SEP]
document tokens
[SEP]
```

于是 Query 和 Document 不再是两个互相不知道对方存在的固定向量。

Transformer 可以针对“当前这一对 Query-Document”重新计算表示：

- Query 中的词可以直接关注 Document 中对应的信息；
- Document 的表示会随着当前 Query 改变；
- 更容易利用否定、条件、实体关系、因果关系等细粒度信息；
- 更容易判断“只是主题相似”还是“这篇文档真的回答了问题”。

所以它可以粗略理解为：

```text
score_cross(q, d) = Transformer(q, d)
```

相比：

```text
cosine(f(q), g(d))
```

打分函数表达能力更强。

### 为什么不直接 Cross-Encoder 检索全部文档？

因为每个候选都需要重新执行一次 Query + Document 联合前向传播，成本很高。

因此采用两阶段结构：

```text
大量文档
↓
Bi-Encoder Retriever
↓
Top-5 / Top-100 候选
↓
Cross-Encoder Reranker
↓
Final Top-3 / Top-10
```

本项目就是：

```text
8 Documents
↓
Retriever Top-5
↓
Cross-Encoder 重排
↓
Final Top-3
```

这体现了：

```text
第一阶段：尽量别漏掉好文档（Recall）
第二阶段：把真正相关的排在前面（Precision）
```

注意：Cross-Encoder 并不是数学上保证永远优于 Bi-Encoder。实际效果仍受模型质量、训练数据、领域和语言匹配影响。

---

## 7. Reranker 代码到底在做什么

`rerank()` 先根据候选 index 找回原文：

```text
candidate_indices
↓
documents[index]["text"]
```

然后构造：

```python
[
    [query, document_1],
    [query, document_2],
    [query, document_3],
]
```

交给：

```python
reranker.predict(pairs)
```

得到每一对 Query-Document 的新 relevance score。

接着把：

```text
[index, score]
```

绑在一起，按照 score 从大到小排序，再拆回：

```text
reranked_indices
reranked_scores
```

Reranker score 与 cosine score 不是同一种量，不能直接比较绝对值；只需比较同一批候选里的相对大小。

---

## 8. Context Construction

最终重排后的前三篇：

```python
final_indices = reranked_indices[:3]
```

再通过：

```python
"\n\n".join(selected_texts)
```

把多篇文档拼成一个：

```text
context: str
```

Context 是提供给生成模型的外部证据。

---

## 9. Messages 与 Chat Template

最初项目用手工字符串 Prompt。最终版本改成：

```python
messages = [
    {"role": "system", "content": "..."},
    {"role": "user", "content": "..."}
]
```

这里：

```text
messages
类型：list[dict]
```

它表达“对话的逻辑结构”。

- `system`：规则，例如只根据资料回答
- `user`：本次的 Context + Query

然后：

```python
tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True
)
```

把统一的 messages 结构转换成 Qwen 训练时熟悉的聊天文本格式。

三层不要混：

```text
messages
→ 对话逻辑结构

chat template
→ 模型专属聊天格式

tokenizer
→ 文本变 Token IDs
```

---

## 10. Generation

当前 Generator：

```text
Qwen/Qwen2.5-1.5B-Instruct
```

Generation 数据流：

```text
messages
↓
apply_chat_template()
↓
chat_text: str
↓
tokenizer()
↓
input_ids: torch.Tensor [1, T]
↓
generator.generate()
↓
outputs: torch.Tensor [1, T + new]
↓
切掉前 T 个 Prompt tokens
↓
generated_ids: torch.Tensor [new]
↓
tokenizer.decode()
↓
answer: str
```

为什么要切：

```python
input_length = inputs["input_ids"].shape[1]
generated_ids = outputs[0][input_length:]
```

因为 `generate()` 返回的是：

```text
原输入 tokens + 新生成 tokens
```

而最终只想保留模型新生成的回答。

---

## 11. 本项目出现过的主要数据类型

| 变量 | 类型 | 典型 shape / 含义 |
|---|---|---|
| `query` | `str` | 用户问题 |
| `documents` | `list[dict]` | 原始文档 |
| `texts` | `list[str]` | 文档文本 |
| `document_embeddings` | `numpy.ndarray` | `[N, 384]` |
| `query_embedding` | `numpy.ndarray` | `[384]` |
| `candidate_indices` | NumPy array | `[K]` |
| `messages` | `list[dict]` | system/user 对话 |
| `chat_text` | `str` | Qwen 聊天文本 |
| `input_ids` | `torch.Tensor` | `[1, T]` |
| `outputs` | `torch.Tensor` | `[1, T + new]` |
| `generated_ids` | `torch.Tensor` | `[new]` |
| `answer` | `str` | 最终回答 |

---

## 12. RAG 的一个重要现实：检索正确不代表回答一定正确

项目中实际观察到：

```text
0.5B Generator
→ 即使 Context 正确，也出现明显幻觉

1.5B Generator
→ 指令遵循和 grounding 明显改善
```

因此最终 RAG 质量不是只由 Retriever 决定：

```text
RAG Quality
=
Retrieval Quality
+ Reranking Quality
+ Context Quality
+ Prompt / Instruction Quality
+ Generator Capability
```

本项目的目标是理解完整机制，不继续扩展 FAISS、向量数据库、Hybrid Search、RAGAS 等生产组件。

---

## 13. 运行

安装：

```powershell
python -m pip install -r .\03_semantic_search_rag\requirements.txt
```

运行完整 RAG：

```powershell
python .\03_semantic_search_rag\rag.py
```

第一次运行会从 Hugging Face 下载模型。

---

## 14. 最终复习主线

只要能解释下面这条链，这个项目就没有白做：

```text
Documents
↓
Sentence Embeddings
↓
Retriever
↓
Top-K Candidates
↓
Cross-Encoder Reranker
↓
Final Documents
↓
Context
↓
Messages
↓
Chat Template
↓
Tokenizer
↓
Generator
↓
Answer
```
