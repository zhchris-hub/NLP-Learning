"""Project 02: vector retrieval.

第一版故意不用 FAISS / 向量数据库，而是用 NumPy 手写
cosine similarity，目的是看清 Retriever 的本质。
"""

import numpy as np


def cosine_search(query_embedding, document_embeddings, top_k=3):
    """用余弦相似度返回最相似文档的 index 和 score。

    输入：
        query_embedding:
            numpy.ndarray [d]

        document_embeddings:
            numpy.ndarray [N, d]

        top_k:
            需要召回的候选数量。

    输出：
        top_indices:
            最相关文档在 documents / embedding matrix 中的位置 index。

        top_scores:
            对应的 cosine similarity。
    """

    # Query 向量长度：scalar。
    query_norm = np.linalg.norm(query_embedding)

    # 每一行是一篇文档，所以 axis=1 表示分别对每篇文档的 d 个维度求 norm。
    # 输出 shape：[N]。
    document_norms = np.linalg.norm(
        document_embeddings,
        axis=1
    )

    # [N, d] @ [d] -> [N]
    # 相当于每篇文档都和同一个 Query 做一次点积。
    dot_products = document_embeddings @ query_embedding

    # 防止极端情况下分母为 0。
    eps = 1e-12

    scores = dot_products / (
        query_norm * document_norms + eps
    )

    # argsort 默认从小到大返回 index；
    # [::-1] 把顺序翻转为从大到小；
    # [:top_k] 只取前 top_k 个。
    top_indices = np.argsort(scores)[::-1][:top_k]

    top_scores = scores[top_indices]

    return top_indices, top_scores
