"""Capstone Pipeline 当前阶段检查：Constructor + Retriever。

不下载真实模型；使用固定向量验证：
- chunks[i] <-> embeddings[i] 对齐
- Query Embedding shape [d]
- Cosine Top-K
- index / chunk / score 是否正确绑定

后续实现 rerank / generate / answer 时，本文件会继续扩展。
"""

import numpy as np

from pipeline import RAGPipeline


class ToyEncoder:
    def __init__(self):
        self.received_query = None
        self.received_convert_to_numpy = None

    def encode(
        self,
        query,
        convert_to_numpy=False,
    ):
        self.received_query = query
        self.received_convert_to_numpy = convert_to_numpy

        return np.array(
            [1.0, 0.0],
            dtype=np.float32,
        )


def main():
    chunks = [
        {
            "chunk_id": "a.txt::0",
            "source": "a.txt",
            "chunk_index": 0,
            "start_char": 0,
            "end_char": 5,
            "text": "A",
        },
        {
            "chunk_id": "b.txt::0",
            "source": "b.txt",
            "chunk_index": 0,
            "start_char": 0,
            "end_char": 5,
            "text": "B",
        },
        {
            "chunk_id": "c.txt::0",
            "source": "c.txt",
            "chunk_index": 0,
            "start_char": 0,
            "end_char": 5,
            "text": "C",
        },
    ]

    embeddings = np.array(
        [
            [1.0, 0.0],   # cosine = 1.0
            [0.0, 1.0],   # cosine = 0.0
            [1.0, 1.0],   # cosine ~= 0.707
        ],
        dtype=np.float32,
    )

    encoder = ToyEncoder()

    pipeline = RAGPipeline(
        encoder=encoder,
        chunks=chunks,
        embeddings=embeddings,
    )

    results = pipeline.retrieve(
        "测试问题",
        top_k=2,
    )

    assert encoder.received_query == "测试问题"
    assert (
        encoder.received_convert_to_numpy
        is True
    )

    assert isinstance(results, list)
    assert len(results) == 2

    # 最相似顺序应该是：
    # index 0 -> cosine 1.0
    # index 2 -> cosine 1/sqrt(2)
    assert [
        result["index"]
        for result in results
    ] == [0, 2]

    assert [
        result["chunk_id"]
        for result in results
    ] == [
        "a.txt::0",
        "c.txt::0",
    ]

    assert np.isclose(
        results[0]["retrieval_score"],
        1.0,
    )

    assert np.isclose(
        results[1]["retrieval_score"],
        1 / np.sqrt(2),
    )

    # retrieve() 不应直接修改原 chunks。
    assert "index" not in chunks[0]
    assert "retrieval_score" not in chunks[0]

    # chunks / embeddings 行数不一致必须尽早报错。
    try:
        RAGPipeline(
            encoder=encoder,
            chunks=chunks[:2],
            embeddings=embeddings,
        )
    except ValueError:
        pass
    else:
        raise AssertionError(
            "chunks 与 embeddings 数量不一致时应抛 ValueError"
        )

    print(
        "PASS：RAGPipeline 初始化数据契约与 "
        "Query -> Cosine Top-K -> Chunk 回查已跑通。"
    )


if __name__ == "__main__":
    main()
