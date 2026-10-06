"""第二阶段 A 检查：JSONL -> Embedding -> .npy。

不下载真实 SentenceTransformer，使用 ToyEncoder。
"""

import json
import tempfile
from pathlib import Path

import numpy as np

from indexing import (
    encode_chunks,
    load_chunks,
    load_embeddings,
    save_embeddings,
)


class ToyEncoder:
    def __init__(self):
        self.received_texts = None
        self.received_convert_to_numpy = None

    def encode(
        self,
        texts,
        convert_to_numpy=False,
    ):
        self.received_texts = texts
        self.received_convert_to_numpy = convert_to_numpy

        return np.array(
            [
                [1.0, 0.0, 0.5],
                [0.0, 1.0, 0.2],
            ],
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
            "text": "ABCDE",
        },
        {
            "chunk_id": "b.md::0",
            "source": "b.md",
            "chunk_index": 0,
            "start_char": 0,
            "end_char": 5,
            "text": "FGHIJ",
        },
    ]

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)

        chunks_path = root / "chunks.jsonl"

        with open(
            chunks_path,
            "w",
            encoding="utf-8",
        ) as f:
            for chunk in chunks:
                f.write(
                    json.dumps(
                        chunk,
                        ensure_ascii=False,
                    )
                    + "\n"
                )

        loaded_chunks = load_chunks(
            chunks_path
        )

        assert loaded_chunks == chunks

        encoder = ToyEncoder()

        embeddings = encode_chunks(
            encoder,
            loaded_chunks,
        )

        assert encoder.received_texts == [
            "ABCDE",
            "FGHIJ",
        ]

        assert (
            encoder.received_convert_to_numpy
            is True
        )

        assert isinstance(
            embeddings,
            np.ndarray,
        )

        assert embeddings.shape == (2, 3)

        embeddings_path = (
            root
            / "artifacts"
            / "embeddings.npy"
        )

        result = save_embeddings(
            embeddings,
            embeddings_path,
        )

        assert result is None
        assert embeddings_path.exists()

        loaded_embeddings = load_embeddings(
            embeddings_path
        )

        assert isinstance(
            loaded_embeddings,
            np.ndarray,
        )

        assert np.array_equal(
            loaded_embeddings,
            embeddings,
        )

    # 空 chunks 不应该生成一个语义不明确的 [0, ?] 向量矩阵。
    try:
        encode_chunks(
            ToyEncoder(),
            [],
        )
    except ValueError:
        pass
    else:
        raise AssertionError(
            "encode_chunks([], ...) 应抛 ValueError"
        )

    print(
        "PASS：chunks.jsonl -> list[dict] -> "
        "embeddings [N,d] -> embeddings.npy -> load 已跑通。"
    )


if __name__ == "__main__":
    main()
