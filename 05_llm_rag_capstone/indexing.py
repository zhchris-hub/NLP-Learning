"""Capstone 第二阶段 A：chunks -> embeddings -> 持久化向量矩阵。

这一阶段先不做检索，只负责把第一阶段生成的 chunks.jsonl
转换成可以被 Retriever 使用的向量矩阵 embeddings.npy。
"""

from ast import Raise
import json
from pathlib import Path

import numpy as np

# 将文件中的jsonl中的chunks转化为chunks列表对象提取出来
def load_chunks(chunks_path):
    """读取 JSONL，返回 list[dict]。

    输入：
        chunks_path: str | Path

    输出：
        chunks: list[dict]

    每一行都是一个 chunk，例如：
        {
            "chunk_id": "demo.txt::0",
            "source": "demo.txt",
            "chunk_index": 0,
            "start_char": 0,
            "end_char": 100,
            "text": "..."
        }
    """

    # TODO 1：
    # chunks_path = Path(chunks_path)
    #
    # TODO 2：
    # 检查文件是否存在、是否真的是文件。
    #
    # TODO 3：
    # 用 utf-8 打开 JSONL。
    # 一行一行 json.loads(line)，加入 chunks。
    #
    # 空白行可以跳过。
    #
    # TODO 4：
    # return chunks
    chunks_path = Path(chunks_path)

    if not chunks_path.exists():
        raise FileNotFoundError(
            f"文件不存在: {chunks_path}"
        )

    if not chunks_path.is_file():
        raise IsADirectoryError(
            f"不是文件: {chunks_path}"
        )


    chunks = []

    with open(chunks_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            
            chunks.append(json.loads(line))

    return chunks 

# 将chunks对象中的文本数据转化为对应的句向量并返回embeddings
def encode_chunks(encoder, chunks):
    """把 chunks 中的 text 编码成 numpy.ndarray [N, d]。

    数据流：
        chunks: list[dict]
        -> texts: list[str]
        -> encoder.encode(...)
        -> embeddings: numpy.ndarray [N, d]

    注意：
        embeddings 第 i 行必须和 chunks[i] 对应。
        这个顺序关系后面 Retriever 会直接依赖。
    """

    # TODO 5：
    # 如果 chunks 为空，抛 ValueError。
    #
    # TODO 6：
    # texts = []
    # 遍历 chunks，把 chunk["text"] 加入 texts。
    #
    # TODO 7：
    # embeddings = encoder.encode(
    #     texts,
    #     convert_to_numpy=True,
    # )
    #
    # TODO 8：
    # 确认返回值是二维：
    # embeddings.ndim == 2
    #
    # 并且：
    # embeddings.shape[0] == len(chunks)
    #
    # 不满足时抛 ValueError。
    #
    # TODO 9：
    # return embeddings

    texts = []

    if len(chunks) == 0:
        raise ValueError(
            f"输入chunks为空"
        )

    for chunk in chunks:
        texts.append(chunk["text"])

    embeddings = encoder.encode(
        texts,
        convert_to_numpy=True,
    )

    if not embeddings.ndim == 2 or not embeddings.shape[0] == len(chunks):
        raise ValueError(
            f"返回向量不是二维或者chunks转化数据没对齐"
        )

    return embeddings


# 将转化完成的embeddings向量存到output_path文件下 
def save_embeddings(embeddings, output_path):
    """把向量矩阵保存成 .npy 文件，返回 None。

    例如：
        embeddings.shape == [N, d]

    保存后后面可以：
        loaded = np.load(output_path)

    这里保存的是向量矩阵，不是 chunks 元数据。
    chunks 仍然保存在 chunks.jsonl。
    """

    # TODO 10：
    # output_path = Path(output_path)
    #
    # TODO 11：
    # 创建父目录：
    # output_path.parent.mkdir(
    #     parents=True,
    #     exist_ok=True,
    # )
    #
    # TODO 12：
    # np.save(output_path, embeddings)
    #
    # 不需要显式 return。

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    np.save(output_path, embeddings)

# 将embeddings从其文件中取出来
def load_embeddings(embeddings_path):
    """读取 .npy 并返回 numpy.ndarray。

    这一函数很简单，但后面在线检索会直接复用。
    """

    # TODO 13：
    # embeddings_path = Path(embeddings_path)
    #
    # TODO 14：
    # 检查文件存在且是文件。
    #
    # TODO 15：
    # embeddings = np.load(embeddings_path)
    #
    # TODO 16：
    # return embeddings

    embeddings_path = Path(embeddings_path)

    if not embeddings_path.exists():
        raise FileNotFoundError(
            f"{embeddings_path}文件夹不存在"
        )

    if not embeddings_path.is_file():
        raise IsADirectoryError(
            f"{embeddings_path}该路径是一个文件夹"
        )
    
    embeddings = np.load(embeddings_path)

    return embeddings
