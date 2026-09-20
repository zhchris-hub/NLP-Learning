"""Project 02: minimal RAG orchestration."""
from pathlib import Path

from sentence_transformers import SentenceTransformer

from embed import MODEL_NAME, load_documents, encode_documents
from retrieve import cosine_search


def build_context(documents, indices):
    """TODO P2-3: 把 Top-K 文档拼成可供生成模型使用的 context。"""
    selected_texts = []

    for index in indices:
        document = documents[int(index)]
        selected_texts.append(document["text"])
    
    context = "\n\n".join(selected_texts)

    return context


def answer_query(query, documents, embeddings, encoder):
    """TODO P2-4: query embedding -> retrieve -> context。

    第一阶段只返回 context，不急着调用 LLM。
    """
    query_embedding = encoder.encode(query)

    top_indices, top_scores = cosine_search(query_embedding, embeddings, 3)

    context = build_context(documents, top_indices)

    return context


def main():
    model = SentenceTransformer(MODEL_NAME)
    query = "RAG是怎么检索相关资料的?"

    base_dir = Path(__file__).resolve().parent

    documents = load_documents(
        base_dir / "data" / "documents.jsonl"
    )

    embeddings = encode_documents(model, documents)

    context = answer_query(query, documents, embeddings, model)

    print(f"Query:\n{query}")

    print("\nRetrieved Context:\n")

    print(context)

if __name__ == "__main__":
    main()