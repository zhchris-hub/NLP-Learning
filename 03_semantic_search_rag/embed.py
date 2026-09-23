"""Project 02: document loading and sentence embeddings.

职责：
    documents.jsonl
        -> load_documents()
        -> list[dict]
        -> encode_documents()
        -> numpy.ndarray [N, d]
"""

import json
from pathlib import Path

from sentence_transformers import SentenceTransformer


MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def load_documents(path: str | Path) -> list[dict]:
    """读取 JSONL 文档。

    JSONL 每一行都是一个独立 JSON 对象，例如：
        {"id": 1, "text": "BERT 是 Encoder-only Transformer..."}

    返回：
        list[dict]
    """
    documents = []

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            documents.append(json.loads(line))

    return documents


def encode_documents(model, documents):
    """把文档文本编码成 sentence embeddings。

    输入：
        documents: list[dict]

    中间：
        texts: list[str]

    输出：
        embeddings: numpy.ndarray [N, d]

    当前模型中 d=384。
    """
    texts = []

    for document in documents:
        texts.append(document["text"])

    embeddings = model.encode(texts)

    return embeddings


def main():
    """最小 sanity check：确认文档可以正确转成向量矩阵。"""
    base_dir = Path(__file__).resolve().parent

    documents = load_documents(
        base_dir / "data" / "documents.jsonl"
    )

    encoder = SentenceTransformer(MODEL_NAME)

    embeddings = encode_documents(
        encoder,
        documents
    )

    print(f"Loaded {len(documents)} documents.")
    print("Embeddings type:", type(embeddings))
    print("Embeddings shape:", embeddings.shape)


if __name__ == "__main__":
    main()
