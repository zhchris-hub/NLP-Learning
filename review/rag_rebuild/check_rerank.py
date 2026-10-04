"""RAG 重建 · 第 3 关检查入口。

不下载真实 Cross-Encoder。
使用 ToyReranker 检查：
- candidate index -> document text
- [query, document] pair 构造
- predict(pairs)
- index / score 绑定
- 按 relevance score 从高到低排序
"""

import numpy as np

from rerank import rerank


class ToyReranker:
    def __init__(self):
        self.received_pairs = None

    def predict(self, pairs):
        self.received_pairs = pairs

        # 对传入顺序 [2, 0, 3] 分别返回固定分数：
        # index 2 -> 0.25
        # index 0 -> 0.90
        # index 3 -> -0.40
        return np.array(
            [0.25, 0.90, -0.40],
            dtype=np.float32,
        )


def main():
    query = "RAG 是怎么工作的？"

    documents = [
        {
            "id": 101,
            "text": "RAG 会先检索外部资料，再把资料交给生成模型。",
        },
        {
            "id": 205,
            "text": "LoRA 是一种参数高效微调方法。",
        },
        {
            "id": 309,
            "text": "Retriever 会从文档集合中召回候选。",
        },
        {
            "id": 412,
            "text": "BERT 是 Encoder-only Transformer。",
        },
    ]

    candidate_indices = np.array(
        [2, 0, 3],
        dtype=np.int64,
    )

    toy = ToyReranker()

    reranked_indices, reranked_scores = rerank(
        query,
        documents,
        candidate_indices,
        toy,
    )

    print("received pairs:")
    for pair in toy.received_pairs:
        print(pair)

    print("\nreranked_indices:", reranked_indices)
    print("reranked_scores:", reranked_scores)

    expected_pairs = [
        [query, documents[2]["text"]],
        [query, documents[0]["text"]],
        [query, documents[3]["text"]],
    ]

    assert toy.received_pairs == expected_pairs

    # index 0 的 score 最高，其次 2，最后 3。
    assert reranked_indices == [0, 2, 3]

    assert np.allclose(
        reranked_scores,
        [0.90, 0.25, -0.40],
        atol=1e-6,
    )

    assert all(
        isinstance(index, int)
        for index in reranked_indices
    )

    assert all(
        isinstance(score, float)
        for score in reranked_scores
    )

    # 特别提醒：这里返回的是 documents 的位置 index，
    # 不是 documents[index]["id"]。
    assert reranked_indices[0] == 0
    assert documents[reranked_indices[0]]["id"] == 101

    print(
        "\nPASS：Retriever candidate indices -> "
        "Cross-Encoder pairs -> relevance scores -> "
        "reranked indices 已跑通。"
    )


if __name__ == "__main__":
    main()
