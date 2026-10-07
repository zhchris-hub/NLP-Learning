# 05 — LLM + RAG Capstone

状态：**✅ 完成**

这是前面 Hugging Face、BERT、Semantic Search / RAG、LoRA 学习后的综合工程项目。目标不是堆框架，而是把一条完整知识库问答链拆清楚、跑通、评测，并通过 HTTP API 提供服务。

## 1. 系统架构

```text
                    OFFLINE

TXT / Markdown
      ↓
load_documents()
      ↓
chunk_document()
      ↓
chunks.jsonl
      ↓
SentenceTransformer
      ↓
embeddings.npy


                    ONLINE

User Query
      ↓
SentenceTransformer
      ↓
query_embedding [d]
      ↓
Cosine Retriever
      ↓
Top-K chunks
      ↓
Cross-Encoder Reranker
      ↓
Final evidence
      ↓
Context Builder
      ↓
Qwen2.5-Instruct
      ↓
Answer + Sources


                  EVALUATION

fixed eval cases
      ↓
Retrieval Hit@K
      +
Answer keyword/source checks
      ↓
Error Analysis


                    SERVICE

HTTP Request
      ↓
FastAPI /ask
      ↓
RAGPipeline.answer()
      ↓
JSON Response
```

## 2. 核心文件

```text
05_llm_rag_capstone/
├── config.py               # 路径、模型名、Top-K、chunk 参数
│
├── ingest.py               # 文档读取、切块、JSONL
├── build_kb.py             # 离线文本入库入口
├── check_ingest.py
│
├── indexing.py             # chunks -> embeddings -> .npy
├── build_index.py          # 向量索引构建入口
├── check_indexing.py
│
├── pipeline.py             # 核心：完整在线 RAG 业务流程
├── runtime.py              # 加载真实模型与 artifacts，装配 RAGPipeline
├── run_rag.py              # 命令行问答入口
├── check_pipeline.py
├── check_pipeline_full.py
│
├── data/
│   ├── raw/                # 虚构教学知识库
│   └── eval_cases.jsonl    # 固定评测集
│
├── evaluate.py             # Retrieval / Answer Evaluation
├── run_evaluation.py       # 真实评测入口
├── check_evaluate.py
│
├── app.py                  # FastAPI 网络服务
├── check_all.py            # 不下载真实模型的快速总验收
├── requirements.txt
└── .gitignore
```

最核心的在线模块是：

```python
RAGPipeline.answer()
```

它负责：

```text
retrieve()
→ rerank()
→ build_context()
→ generate()
→ Answer + Sources
```

## 3. 使用的模型

### Encoder

```text
sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
```

用于知识库 Chunk 与 Query 的 Bi-Encoder Embedding。

### Reranker

```text
cross-encoder/mmarco-mMiniLMv2-L12-H384-v1
```

对 Retriever 召回结果重新打分排序。

### Generator

```text
Qwen/Qwen2.5-1.5B-Instruct
```

根据最终 Context 生成答案。

## 4. 从零运行

安装依赖：

```powershell
pip install -r .\05_llm_rag_capstone\requirements.txt
```

构建知识库：

```powershell
python .\05_llm_rag_capstone\build_kb.py
```

生成 Embedding：

```powershell
python .\05_llm_rag_capstone\build_index.py
```

命令行问答：

```powershell
python .\05_llm_rag_capstone\run_rag.py --query "开发板可以借用多久？"
```

## 5. Evaluation

快速 Toy 检查：

```powershell
python .\05_llm_rag_capstone\check_evaluate.py
```

真实评测：

```powershell
python .\05_llm_rag_capstone\run_evaluation.py
```

当前固定教学集实测：

```text
Retrieval:
5 / 5
Hit@K = 1.0

Answer:
4 / 5
Pass Rate = 0.8
```

最后一题实际回答语义正确：

```text
“关于设备损坏后的赔偿金额并没有明确规定，
因此无法给出具体的赔偿金额信息。”
```

但自动评测要求字面包含“资料不足”，因此被判失败。这是一个典型的关键词评测 false negative，也说明简单字符串匹配不能等价于完整语义评测。

另外，当前知识库只有少量教学 Chunk，因此 Hit@5=1.0 只能说明这套评测链路与当前 toy corpus 工作正常，不能据此推断 Retriever 在大规模知识库中的泛化能力。

## 6. FastAPI

启动：

```powershell
uvicorn app:app --app-dir .\05_llm_rag_capstone --reload
```

健康检查：

```text
GET /health
```

RAG 问答：

```text
POST /ask
```

请求示例：

```json
{
  "question": "开发板可以借用多久？",
  "retrieve_top_k": 5,
  "final_top_k": 3
}
```

响应：

```json
{
  "query": "开发板可以借用多久？",
  "answer": "开发板可以借用七天。",
  "sources": [
    {
      "chunk_id": "equipment.txt::0",
      "source": "equipment.txt",
      "text": "...",
      "retrieval_score": 0.31,
      "rerank_score": 2.04
    }
  ]
}
```

FastAPI 自动文档：

```text
http://127.0.0.1:8000/docs
```

## 7. 设计重点

这个项目刻意保留底层数据流：

- 文档与 Embedding 分开持久化；
- `chunks[i]` 与 `embeddings[i]` 严格一一对应；
- Retriever 手写 cosine similarity，而不是直接调用向量数据库；
- Bi-Encoder 负责高召回，Cross-Encoder 负责精排；
- Context 在最后一步才从结构化 `list[dict]` 转为字符串；
- Generator 使用 Chat Template，并只 decode 新生成的 token；
- `answer()` 返回结构化 Sources，方便 Evaluation 与 API 复用；
- Retrieval Evaluation 与 Answer Evaluation 分开，便于定位错误层级；
- FastAPI 只负责网络包装，不改变 RAG 核心逻辑；
- 模型采用 lazy loading，避免每次请求重复加载。

## 8. 当前范围与限制

第一版没有加入：

- PDF 解析；
- FAISS / Milvus / Elasticsearch 等向量数据库；
- Hybrid Search / BM25；
- LLM-as-a-Judge；
- Agent；
- Query Rewrite；
- 复杂前端；
- 生产级并发、鉴权、监控和缓存。

LoRA 作为前一个独立项目已经学习完成，但没有为了“功能更多”强行接入本项目；之前 toy SFT Adapter 也不能直接视为 RAG 生成质量提升证据。

## 9. 快速总验收

不加载真实 Hugging Face 模型：

```powershell
python .\05_llm_rag_capstone\check_all.py
```

真实链路再分别运行：

```powershell
python .\05_llm_rag_capstone\run_rag.py --query "开发板可以借用多久？"
python .\05_llm_rag_capstone\run_evaluation.py
uvicorn app:app --app-dir .\05_llm_rag_capstone --reload
```

这个项目的完成标准不是“代码文件存在”，而是能够解释离线数据流、在线数据流、关键数据结构、Embedding shape、Retriever / Reranker 分工、Evaluation 的含义，以及 FastAPI 如何包装 `RAGPipeline.answer()`。
