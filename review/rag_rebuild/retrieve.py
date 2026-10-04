"""RAG 重建 · 第 2 关：Cosine Retriever。

目标：
query_embedding      [d]
document_embeddings  [N, d]
        ↓
cosine scores         [N]
        ↓
Top-K indices / scores
"""

import numpy as np


def cosine_search(
    query_embedding,
    document_embeddings,
    top_k=3,
):
    """返回最相似文档的位置 index 和 cosine score。

    输入：
        query_embedding:
            numpy.ndarray [d]

        document_embeddings:
            numpy.ndarray [N, d]

    输出：
        top_indices:
            numpy.ndarray [K]

        top_scores:
            numpy.ndarray [K]
    """

    # TODO 1：
    # 计算 query 向量长度：
    # query_norm -> scalar
    query_norm = np.linalg.norm(query_embedding)
    # TODO 2：
    # 对 document_embeddings 的每一行求长度：
    # document_norms -> [N]
    #
    # 这里要注意 axis。

    document_norms = np.linalg.norm(
        document_embeddings,
        axis=1
    )

    # TODO 3：
    # 做矩阵乘法：
    # [N, d] @ [d] -> [N]
    #
    # 得到每篇文档和 query 的点积。

    dot_products = document_embeddings @ query_embedding

    # TODO 4：
    # cosine：
    # dot_products / (query_norm * document_norms)
    #
    # 可以加一个很小的 eps 防止除 0。
    #
    # scores shape -> [N]

    eps = 1e-12

    scores = dot_products / (document_norms * query_norm + eps)

    # TODO 5：
    # np.argsort(scores) 默认从小到大返回 index。
    #
    # 把它翻转成从大到小，
    # 再取前 top_k：
    # top_indices -> [K]

    top_indices = np.argsort(scores)[::-1][:top_k]

    # TODO 6：
    # 根据 top_indices 从 scores 中取出 top_scores。

    top_scores = scores[top_indices]

    # TODO 7：
    # return top_indices, top_scores

    return top_indices , top_scores
