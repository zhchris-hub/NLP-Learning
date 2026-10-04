"""RAG 重建 · 第 3 关：Cross-Encoder Reranker。

输入：
    query: str
    documents: list[dict]
    candidate_indices: Retriever 返回的候选位置 index
    reranker: CrossEncoder 或兼容 predict(pairs) 的对象

输出：
    reranked_indices
    reranked_scores

注意：
candidate_indices 是 documents 列表中的位置，
不是 document["id"]。
"""


RERANKER_MODEL_NAME = (
    "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
)


def rerank(
    query,
    documents,
    candidate_indices,
    reranker,
):
    """对 Retriever 候选做 Cross-Encoder 重排。"""

    # TODO 1：
    # 构造 pairs = []。
    #
    # 对每个 candidate index：
    #   documents[int(index)] -> document
    #   document["text"]      -> document_text
    #   [query, document_text] 加入 pairs
    #
    # 最终类似：
    # [
    #     [query, doc_text_1],
    #     [query, doc_text_2],
    #     ...
    # ]

    pairs = []

    for index in candidate_indices:
        document = documents[int(index)]

        pairs.append([query, document["text"]])

    # TODO 2：
    # scores = reranker.predict(pairs)
    #
    # 一个 pair 对应一个 relevance score。

    scores = reranker.predict(pairs)
    
    # TODO 3：
    # 把 candidate index 和 score 绑在一起。
    #
    # results 中每一项可以是：
    # [int(index), float(score)]

    results = []

    for index , score in zip(candidate_indices, scores):

        results.append([int(index), float(score)])

    # TODO 4：
    # 按每一项的 score 从大到小排序。
    #
    # 可以：
    # 1. 单独写 get_score(item)
    # 2. 或使用 lambda
    #
    # 你选自己更顺手的方式。

    def get_score(item):
        return item[1]

    results.sort(
        key=get_score,
        reverse=True
    )

    # TODO 5：
    # 排序后，再拆成：
    # reranked_indices
    # reranked_scores
    reranked_indices = []
    reranked_scores = []

    for index, score in results:
        reranked_indices.append(index)
        reranked_scores.append(score)

    # TODO 6：
    # return reranked_indices, reranked_scores

    return reranked_indices, reranked_scores