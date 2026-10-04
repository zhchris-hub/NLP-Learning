# RAG 闭卷重建

状态：前三关已完成；后半段与最终总入口骨架已就绪。

## 完整路线

```text
Documents
↓
Sentence Embeddings
↓
Cosine Retriever
↓
Top-K Candidates
↓
Cross-Encoder Reranker
↓
Final Top-3
↓
Context
↓
Messages
↓
Chat Template
↓
Tokenizer
↓
Qwen Generator
↓
Answer
```

## 当前目录

```text
review/rag_rebuild/
├── README.md
├── requirements.txt
├── data/
│   └── documents.jsonl
├── embed.py
├── check_embed.py
├── retrieve.py
├── check_retrieve.py
├── rerank.py
├── check_rerank.py
├── rag.py
└── check_rag.py
```

前三个核心模块已经由你重建完成：

```text
embed.py
retrieve.py
rerank.py
```

现在只需要完成 `rag.py` 中剩余 TODO。

## 后半段 1：Context

```text
reranked_indices
↓
documents[index]["text"]
↓
selected_texts: list[str]
↓
"\n\n".join(...)
↓
context: str
```

实现：

```python
build_context(documents, indices)
```

## 后半段 2：两阶段检索串联

实现：

```python
answer_query(
    query,
    documents,
    embeddings,
    encoder,
    reranker,
)
```

数据流：

```text
query: str
↓
encoder.encode()
↓
query_embedding [d]
↓
cosine_search(..., top_k=5)
↓
candidate_indices [5]
↓
rerank(...)
↓
reranked_indices
↓
[:3]
↓
build_context()
↓
context: str
```

## 后半段 3：Messages

实现：

```python
build_messages(query, context)
```

目标类型：

```text
messages: list[dict]
```

包含：

```text
system
→ 回答规则

user
→ Context + Query
```

注意三层不要混：

```text
messages
→ 对话逻辑结构

apply_chat_template
→ 模型专属聊天文本

tokenizer
→ 文本变 Token IDs
```

## 后半段 4：Generator

实现：

```python
generate_answer(
    messages,
    tokenizer,
    generator,
)
```

核心数据流：

```text
messages
↓
apply_chat_template()
↓
chat_text: str
↓
tokenizer()
↓
input_ids: Tensor [1,T]
↓
generator.generate()
↓
outputs: Tensor [1,T+new]
↓
切掉前 T 个 Prompt tokens
↓
generated_ids: Tensor [new]
↓
decode()
↓
answer: str
```

## 后半段 5：最终 main()

`main()` 负责把所有模块按顺序串起来：

```text
加载 Encoder / Reranker
↓
读取 documents.jsonl
↓
文档 Embedding
↓
Retriever + Reranker
↓
Context
↓
Messages
↓
加载 Qwen tokenizer / generator
↓
Generate
↓
打印 Query / Context / Answer
```

真实模型配置沿用原项目：

```text
Retriever Encoder:
sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2

Reranker:
cross-encoder/mmarco-mMiniLMv2-L12-H384-v1

Generator:
Qwen/Qwen2.5-1.5B-Instruct
```

## 检查方式

前三关：

```powershell
python .\review\rag_rebuild\check_embed.py
python .\review\rag_rebuild\check_retrieve.py
python .\review\rag_rebuild\check_rerank.py
```

后半段全部完成后：

```powershell
python .\review\rag_rebuild\check_rag.py
```

这个检查使用 Toy Encoder / Toy Reranker / Toy Tokenizer / Toy Generator，
不下载真实模型，但会完整验证：

```text
Embedding
→ Retriever
→ Reranker
→ Context
→ Messages
→ Chat Template
→ Generate
→ Answer
```

如果 Toy 全链路通过，再运行真实版本：

```powershell
python .\review\rag_rebuild\rag.py
```

真实版本首次运行可能需要下载多个 Hugging Face 模型。

## 最后应掌握的数据类型

| 变量 | 类型 | 典型 shape / 含义 |
|---|---|---|
| query | str | 用户问题 |
| documents | list[dict] | 原始文档 |
| texts | list[str] | 文档文本 |
| document_embeddings | numpy.ndarray | [N,d] |
| query_embedding | numpy.ndarray | [d] |
| candidate_indices | numpy.ndarray | [K] |
| context | str | 最终检索资料 |
| messages | list[dict] | system/user 对话 |
| chat_text | str | 模型聊天文本 |
| input_ids | torch.Tensor | [1,T] |
| outputs | torch.Tensor | [1,T+new] |
| generated_ids | torch.Tensor | [new] |
| answer | str | 最终回答 |

完成 `rag.py` 和 `check_rag.py` 后，这次 RAG 重建就结束。
