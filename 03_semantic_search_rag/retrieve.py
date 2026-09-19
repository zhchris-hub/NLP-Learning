"""Project 02: vector retrieval.

第一版先自己用 NumPy 写 cosine similarity，不上 FAISS。
"""
import numpy as np

def cosine_search(query_embedding, document_embeddings, top_k=3):
    """TODO P2-2: 返回最相似文档的 index 和 score。"""
    query_norm = np.linalg.norm(query_embedding)

    document_norm = np.linalg.norm(
        document_embeddings,
        axis=1
    )

    dot_products = document_embeddings @ query_embedding

    eps = 1e-12
    scores = dot_products / (
        query_norm * document_norm + eps
    )

    top_indices = np.argsort(scores)[::-1][:top_k]
    top_scores = scores[top_indices]

    return top_indices, top_scores