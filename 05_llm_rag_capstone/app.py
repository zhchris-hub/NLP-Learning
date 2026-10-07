"""FastAPI 服务入口。

接口：
    GET  /health
    POST /ask

真实模型采用 lazy loading：
只有第一次调用 /ask 时才构建并缓存 RAGPipeline。
"""

from fastapi import (
    FastAPI,
    HTTPException,
)
from pydantic import (
    BaseModel,
    Field,
)

from config import (
    DEFAULT_FINAL_TOP_K,
    DEFAULT_RETRIEVE_TOP_K,
)
from runtime import build_pipeline


app = FastAPI(
    title="LLM + RAG Capstone",
    version="1.0.0",
)

_pipeline = None


def get_pipeline():
    """第一次请求时加载真实模型，之后复用同一个 Pipeline。"""

    global _pipeline

    if _pipeline is None:
        _pipeline = build_pipeline(
            use_reranker=True
        )

    return _pipeline


class AskRequest(BaseModel):
    """POST /ask 的请求体。"""

    question: str

    retrieve_top_k: int = Field(
        default=DEFAULT_RETRIEVE_TOP_K,
        ge=1,
    )

    final_top_k: int = Field(
        default=DEFAULT_FINAL_TOP_K,
        ge=1,
    )


@app.get("/health")
def health():
    """轻量健康检查，不触发模型加载。"""

    return {
        "status": "ok"
    }


@app.post("/ask")
def ask(request: AskRequest):
    """把 HTTP 请求转换成 RAGPipeline.answer() 调用。"""

    if not request.question.strip():
        raise HTTPException(
            status_code=400,
            detail="question 不能为空。",
        )

    pipeline = get_pipeline()

    return pipeline.answer(
        request.question,
        retrieve_top_k=(
            request.retrieve_top_k
        ),
        final_top_k=(
            request.final_top_k
        ),
    )
