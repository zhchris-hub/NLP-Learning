"""RAG 重建 · 第 2 关检查入口。

使用固定 NumPy 向量检查：
- norm
- dot product
- cosine similarity
- argsort
- Top-K
"""

import numpy as np

from retrieve import cosine_search


def main():
    query_embedding = np.array(
        [1.0, 0.0],
        dtype=np.float32,
    )

    document_embeddings = np.array(
        [
            [1.0, 0.0],   # cosine = 1.0
            [0.0, 1.0],   # cosine = 0.0
            [1.0, 1.0],   # cosine ≈ 0.7071
        ],
        dtype=np.float32,
    )

    top_indices, top_scores = cosine_search(
        query_embedding,
        document_embeddings,
        top_k=2,
    )

    print("top_indices:", top_indices)
    print("top_scores:", top_scores)

    assert isinstance(
        top_indices,
        np.ndarray,
    )

    assert isinstance(
        top_scores,
        np.ndarray,
    )

    assert top_indices.shape == (2,)
    assert top_scores.shape == (2,)

    assert np.array_equal(
        top_indices,
        np.array([0, 2]),
    )

    assert np.allclose(
        top_scores,
        np.array(
            [1.0, 1.0 / np.sqrt(2.0)]
        ),
        atol=1e-6,
    )

    print(
        "\nPASS：Cosine Retriever 已正确完成 "
        "[N,d] @ [d] -> [N] -> Top-K。"
    )


if __name__ == "__main__":
    main()
