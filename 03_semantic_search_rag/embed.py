"""Project 02: build document embeddings."""

import json
from pathlib import Path

from sentence_transformers import SentenceTransformer
from retrieve import cosine_search

MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def load_documents(path: str | Path) -> list[dict]:
    documents = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            documents.append(json.loads(line))
    return documents


def encode_documents(model, documents):
    """TODO P2-1: texts -> embeddings，理解输出 shape [N, d]。"""
    texts = []

    for document in documents:
        texts.append(document["text"]) 

    embeddings = model.encode(
        texts
    )

    return embeddings

def main():
    base_dir = Path(__file__).resolve().parent
    docs = load_documents(base_dir / "data" / "documents.jsonl")
    model = SentenceTransformer(MODEL_NAME)

    # 等 Project 02 开始时再实现。
    embeddings = encode_documents(
        model,
        docs
    )

    print(f"Loaded {len(docs)} documents.")

    print("embeddings type:", type(embeddings))
    print("embeddings shape:", embeddings.shape)
    
    query = "RAG是怎么检索相关资料的?"

    query_embedding = model.encode(query)

    print("query embedding shape: ", query_embedding.shape)

    top_indices, top_scores = cosine_search(query_embedding, embeddings, 3)
    
    print(f"\nQuery: {query}")
    print("\nTop-3:")
    
    for rank, (index, score) in enumerate(
        zip(top_indices, top_scores),
        start=1
    ):
        document = docs[int(index)]

        print(
            f"{rank}. "
            f"score={score:.4f} "
            f"id={document['id']}"
        )

        print(f"{document['text']}")


if __name__ == "__main__":
    main()
