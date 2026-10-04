"""RAG 重建 · 第 1 关：Documents -> Sentence Embeddings。

沿用原项目接口：

JSONL
  -> load_documents()
  -> documents: list[dict]
  -> encode_documents()
  -> embeddings: numpy.ndarray [N, d]
"""

import json
from pathlib import Path


MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def load_documents(path: str | Path) -> list[dict]:
    """读取 JSONL 文档并返回 list[dict]。

    JSONL 每一行都是一个 JSON 对象，例如：
        {"id": 1, "text": "BERT 是 Encoder-only Transformer。"}
    """

    # TODO 1：
    # 创建空列表 documents。
    #
    # TODO 2：
    # 以 utf-8 文本方式打开 path。
    #
    # TODO 3：
    # 一行一行读取，用 json.loads(line) 把字符串变成 dict，
    # 再加入 documents。
    #
    # TODO 4：
    # return documents。

    documents = []

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            documents.append(json.loads(line))
        
    return documents


def encode_documents(model, documents):
    """把文档文本编码成 sentence embeddings。

    输入：
        documents: list[dict]

    中间：
        texts: list[str]

    输出：
        embeddings: numpy.ndarray [N, d]
    """

    # TODO 5：
    # 创建 texts = []。
    #
    # TODO 6：
    # 遍历 documents，把每个 document["text"] 加入 texts。
    #
    # TODO 7：
    # 调用 model.encode(texts)。
    #
    # TODO 8：
    # return embeddings。

    texts = []

    for document in documents:
        texts.append(document["text"])

    embeddings = model.encode(
        texts
    )

    return embeddings