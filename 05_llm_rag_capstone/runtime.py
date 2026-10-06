"""真实模型装配：把离线 artifacts 和在线模型组装成 RAGPipeline。

这个文件主要是工程 glue code，不引入新算法。
"""

from sentence_transformers import (
    CrossEncoder,
    SentenceTransformer,
)
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
)

from config import (
    CHUNKS_PATH,
    EMBEDDINGS_PATH,
    ENCODER_MODEL_NAME,
    GENERATOR_MODEL_NAME,
    RERANKER_MODEL_NAME,
)
from indexing import (
    load_chunks,
    load_embeddings,
)
from pipeline import RAGPipeline


def build_pipeline(
    use_reranker=True,
):
    """加载真实数据与模型，返回可直接 answer() 的 RAGPipeline。"""

    chunks = load_chunks(
        CHUNKS_PATH
    )

    embeddings = load_embeddings(
        EMBEDDINGS_PATH
    )

    encoder = SentenceTransformer(
        ENCODER_MODEL_NAME
    )

    if use_reranker:
        reranker = CrossEncoder(
            RERANKER_MODEL_NAME
        )
    else:
        reranker = None

    tokenizer = AutoTokenizer.from_pretrained(
        GENERATOR_MODEL_NAME
    )

    generator = AutoModelForCausalLM.from_pretrained(
        GENERATOR_MODEL_NAME
    )

    pipeline = RAGPipeline(
        encoder=encoder,
        chunks=chunks,
        embeddings=embeddings,
        reranker=reranker,
        tokenizer=tokenizer,
        generator=generator,
    )

    return pipeline
