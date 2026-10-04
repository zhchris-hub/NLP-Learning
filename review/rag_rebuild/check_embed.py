"""RAG 重建 · 第 1 关检查入口。

不下载真实 SentenceTransformer。
使用 ToyEncoder 专门检查数据结构和 Shape。
"""

import json
import tempfile
from pathlib import Path

import numpy as np

from embed import encode_documents, load_documents


class ToyEncoder:
    def __init__(self):
        self.received_texts = None

    def encode(self, texts):
        self.received_texts = texts

        # 3 篇文档 -> 3 个 4 维向量。
        return np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
            ],
            dtype=np.float32,
        )


def main():
    expected_documents = [
        {"id": 1, "text": "BERT 是 Encoder-only Transformer。"},
        {"id": 2, "text": "RAG 会先检索外部资料。"},
        {"id": 3, "text": "LoRA 是参数高效微调方法。"},
    ]

    # 临时构造一个真正的 JSONL 文件，检查 load_documents()。
    with tempfile.TemporaryDirectory() as temp_dir:
        path = Path(temp_dir) / "documents.jsonl"

        with open(path, "w", encoding="utf-8") as f:
            for document in expected_documents:
                f.write(
                    json.dumps(
                        document,
                        ensure_ascii=False,
                    )
                    + "\n"
                )

        documents = load_documents(path)

    print("documents type:", type(documents))
    print("documents:", documents)

    assert isinstance(documents, list)
    assert documents == expected_documents

    encoder = ToyEncoder()

    embeddings = encode_documents(
        encoder,
        documents,
    )

    print("\nencoder received:", encoder.received_texts)
    print("embeddings type:", type(embeddings))
    print("embeddings shape:", embeddings.shape)
    print("embeddings dtype:", embeddings.dtype)

    expected_texts = [
        document["text"]
        for document in expected_documents
    ]

    assert encoder.received_texts == expected_texts
    assert isinstance(embeddings, np.ndarray)
    assert embeddings.shape == (3, 4)
    assert np.issubdtype(
        embeddings.dtype,
        np.floating,
    )

    print(
        "\nPASS：JSONL -> list[dict] -> list[str] "
        "-> numpy.ndarray [N, d] 已跑通。"
    )


if __name__ == "__main__":
    main()
