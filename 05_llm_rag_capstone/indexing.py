"""向量索引持久化：chunks.jsonl -> embeddings.npy。"""

import json
from pathlib import Path

import numpy as np


def load_chunks(chunks_path):
    """读取 chunks JSONL，返回 list[dict]。"""

    chunks_path = Path(
        chunks_path
    )

    if not chunks_path.exists():
        raise FileNotFoundError(
            f"文件不存在: {chunks_path}"
        )

    if not chunks_path.is_file():
        raise IsADirectoryError(
            f"路径不是文件: {chunks_path}"
        )

    chunks = []

    with open(
        chunks_path,
        "r",
        encoding="utf-8",
    ) as f:
        for line in f:
            if not line.strip():
                continue

            chunks.append(
                json.loads(line)
            )

    return chunks


def encode_chunks(
    encoder,
    chunks,
):
    """把 chunk 文本编码为 numpy.ndarray [N, d]。

    embeddings[i] 必须与 chunks[i] 一一对应。
    """

    if not chunks:
        raise ValueError(
            "输入 chunks 不能为空。"
        )

    texts = []

    for chunk in chunks:
        texts.append(
            chunk["text"]
        )

    embeddings = encoder.encode(
        texts,
        convert_to_numpy=True,
    )

    if (
        embeddings.ndim != 2
        or embeddings.shape[0]
        != len(chunks)
    ):
        raise ValueError(
            "Embedding shape 与 chunks "
            "数量不匹配。"
        )

    return embeddings


def save_embeddings(
    embeddings,
    output_path,
):
    """把向量矩阵保存为 .npy。"""

    output_path = Path(
        output_path
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    np.save(
        output_path,
        embeddings,
    )


def load_embeddings(
    embeddings_path,
):
    """从 .npy 读取向量矩阵。"""

    embeddings_path = Path(
        embeddings_path
    )

    if not embeddings_path.exists():
        raise FileNotFoundError(
            f"文件不存在: {embeddings_path}"
        )

    if not embeddings_path.is_file():
        raise IsADirectoryError(
            f"路径不是文件: {embeddings_path}"
        )

    return np.load(
        embeddings_path
    )
