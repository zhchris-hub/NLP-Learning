# Project 04 — LLM + RAG Capstone

**状态：核心在线 RAG 主链已完成；剩余 Evaluation + FastAPI + 最终真实链验收。**

这个项目把前面的 Embedding / Retriever / Reranker / Generator / LoRA 学习成果组织成一个可运行、可评估、可提供 API 的知识库问答系统。

## 1. 当前已经完成

```text
离线构建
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
✅

在线主链
Query
↓
Retriever
↓
Cross-Encoder Reranker
↓
Context Builder
↓
Qwen Generator
↓
Answer + Sources
✅
```

## 2. 当前目录

```text
05_llm_rag_capstone/
├── config.py
│
├── ingest.py
├── build_kb.py
├── check_ingest.py
│
├── indexing.py
├── build_index.py
├── check_indexing.py
│
├── pipeline.py
├── check_pipeline.py
├── check_pipeline_full.py
├── runtime.py
├── run_rag.py
│
├── data/
│   ├── raw/
│   └── eval_cases.jsonl
│
├── evaluate.py
├── check_evaluate.py
├── run_evaluation.py
│
├── app.py
└── requirements.txt
```

## 3. 明天收尾顺序

### A. 先验收完整 Toy Pipeline

```powershell
python .\05_llm_rag_capstone\check_pipeline_full.py
```

它不下载模型，验证：

```text
retrieve
→ rerank
→ build_context
→ generate
→ answer
→ sources
```

如果这里 PASS，说明在线主链的数据契约已经闭环。

### B. 跑真实 RAG

先确保离线 artifacts 已构建：

```powershell
python .\05_llm_rag_capstone\build_kb.py
python .\05_llm_rag_capstone\build_index.py
```

然后：

```powershell
python .\05_llm_rag_capstone\run_rag.py --query "开发板可以借用多久？"
```

真实模型：

```text
Encoder:
sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2

Reranker:
cross-encoder/mmarco-mMiniLMv2-L12-H384-v1

Generator:
Qwen/Qwen2.5-1.5B-Instruct
```

### C. 完成 evaluate.py

固定评测集：

```text
data/eval_cases.jsonl
```

当前只做两个透明指标：

```text
Retrieval:
Source Hit@K

Answer:
来源命中
+
最小关键词检查
+
失败案例记录
```

这不是完整语义评测，也不是 LLM-as-a-Judge；先建立固定评测集和 Error Analysis 流程。

实现后：

```powershell
python .\05_llm_rag_capstone\check_evaluate.py
python .\05_llm_rag_capstone\run_evaluation.py
```

### D. 完成 app.py

只保留两个接口：

```text
GET  /health
POST /ask
```

`POST /ask` 输入：

```json
{
  "question": "开发板可以借用多久？",
  "retrieve_top_k": 5,
  "final_top_k": 3
}
```

输出直接复用 `RAGPipeline.answer()`：

```json
{
  "query": "...",
  "answer": "...",
  "sources": [...]
}
```

启动：

```powershell
uvicorn app:app --app-dir .\05_llm_rag_capstone --reload
```

## 4. 最终项目数据流

```text
                 OFFLINE
raw documents
↓
ingest
↓
chunks.jsonl
↓
embedding
↓
embeddings.npy

────────────────────────────

                 ONLINE
Query
↓
query embedding
↓
cosine Retriever
↓
Top-K chunks
↓
Cross-Encoder Reranker
↓
Context + source metadata
↓
Qwen
↓
Answer + Sources

────────────────────────────

                 EVALUATION
fixed cases
↓
Retrieval Hit@K
↓
Answer checks
↓
Error Analysis

────────────────────────────

                 SERVICE
FastAPI
↓
POST /ask
```

## 5. 本项目当前范围

第一版刻意不引入：

- 向量数据库
- PDF 解析
- Agent
- LLM-as-a-Judge
- 大规模训练
- 复杂前端

LoRA 保留为后续可选实验，不把之前四条 toy SFT 数据训练出的 Adapter 当成效果提升证据。

目标是先完成一个数据流清楚、可复现、可评估、可调用的最小完整 RAG 工程。
