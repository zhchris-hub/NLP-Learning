"""Project 02: Cross-Encoder reranking.

为什么需要 Reranker？
---------------------

Bi-Encoder Retriever：
    Query 和 Document 分别编码成固定向量，
    最后用 cosine / dot product 比较。

    Query -> q
    Doc   -> d
    score = cosine(q, d)

优点是快，Document Embedding 可以提前计算；
缺点是 Document 在编码时不知道当前 Query 是什么，
相关性最终被压缩成两个固定向量之间的简单几何关系。

Cross-Encoder：
    把 [Query, Document] 作为一对输入到同一个 Transformer。

    [Query, Document]
          ↓
      Transformer
          ↓
    relevance score

这样 Query token 与 Document token 可以直接通过 Attention 交互。
模型可以针对“当前这一对 Query-Document”重新判断相关性，
更容易区分：
    - 只是主题相似
    - 真正在回答当前问题

因此典型两阶段检索是：
    Retriever：先多召回候选（Recall）
    Reranker：再精细排序（Precision）

Cross-Encoder 更慢，所以一般只重排 Retriever 已经召回的小候选集。
"""

RERANKER_MODEL_NAME = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"


def rerank(query, documents, candidate_indices, reranker):
    """对 Retriever 候选文档做 Cross-Encoder 重排。

    输入：
        query:
            str

        documents:
            list[dict]

        candidate_indices:
            Retriever 返回的文档位置 index。
            注意：它不是 document["id"]。

        reranker:
            sentence_transformers.CrossEncoder 实例。

    输出：
        reranked_indices:
            按 Cross-Encoder relevance score 从高到低排列的 index。

        reranked_scores:
            与上面顺序对应的 relevance score。
    """

    # Cross-Encoder 每次判断一对 [query, document]。
    pairs = []

    for index in candidate_indices:
        document = documents[int(index)]
        document_text = document["text"]

        pair = [query, document_text]
        pairs.append(pair)

    # 一个 pair 对应一个 relevance score。
    scores = reranker.predict(pairs)

    # 先把 document index 和它的新分数绑在一起。
    # 例如：
    #   [
    #       [3, 6.01],
    #       [2, -8.28],
    #       [5, -5.49],
    #   ]
    results = []

    for index, score in zip(candidate_indices, scores):
        results.append(
            [int(index), float(score)]
        )

    # 每一项是 [index, score]，item[1] 就是 score。
    def get_score(item):
        return item[1]

    # reverse=True：按 score 从大到小排序。
    results.sort(
        key=get_score,
        reverse=True
    )

    reranked_indices = []
    reranked_scores = []

    for index, score in results:
        reranked_indices.append(index)
        reranked_scores.append(score)

    return reranked_indices, reranked_scores
