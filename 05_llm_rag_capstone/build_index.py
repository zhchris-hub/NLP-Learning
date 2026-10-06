"""第二阶段 A 总入口：为 chunks.jsonl 构建向量矩阵。"""

from sentence_transformers import SentenceTransformer

from config import (
    CHUNKS_PATH,
    EMBEDDINGS_PATH,
    ENCODER_MODEL_NAME,
)
from indexing import (
    encode_chunks,
    load_chunks,
    save_embeddings,
)


def main():
    chunks = load_chunks(
        CHUNKS_PATH
    )

    if not chunks:
        raise ValueError(
            "chunks.jsonl 为空，请先运行 build_kb.py。"
        )

    encoder = SentenceTransformer(
        ENCODER_MODEL_NAME
    )

    embeddings = encode_chunks(
        encoder,
        chunks,
    )

    save_embeddings(
        embeddings,
        EMBEDDINGS_PATH,
    )

    print("chunk 数量:", len(chunks))
    print("embedding shape:", embeddings.shape)
    print("向量文件:", EMBEDDINGS_PATH)

    return embeddings


if __name__ == "__main__":
    main()
