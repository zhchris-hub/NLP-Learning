"""Capstone 最终阶段：FastAPI 服务入口。

保持接口很小：
    GET  /health
    POST /ask

真实模型采用 lazy loading：
只有第一次调用 /ask 时才构建 RAGPipeline。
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
    version="0.1.0",
)


_pipeline = None


def get_pipeline():
    """第一次需要时加载真实模型，之后复用同一个 Pipeline。"""

    global _pipeline

    if _pipeline is None:
        _pipeline = build_pipeline(
            use_reranker=True
        )

    return _pipeline


class AskRequest(BaseModel):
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
    return {
        "status": "ok"
    }


@app.post("/ask")
def ask(request: AskRequest):
    """调用 RAGPipeline.answer() 并直接返回结构化结果。"""

    # TODO 1：
    # 如果 request.question.strip() 为空：
    #     raise HTTPException(
    #         status_code=400,
    #         detail="question不能为空",
    #     )
    #
    # TODO 2：
    # pipeline = get_pipeline()
    #
    # TODO 3：
    # result = pipeline.answer(
    #     request.question,
    #     retrieve_top_k=request.retrieve_top_k,
    #     final_top_k=request.final_top_k,
    # )
    #
    # TODO 4：
    # return result

    if not request.question.strip():
        raise HTTPException(
            status_code=400,
            detail="question不能为空"
        )

    pipeline = get_pipeline()

    result = pipeline.answer(
        request.question,
        retrieve_top_k=request.retrieve_top_k,
        final_top_k=request.final_top_k,
    )

    return result
