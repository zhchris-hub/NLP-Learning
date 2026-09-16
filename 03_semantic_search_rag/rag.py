"""Project 02: minimal RAG orchestration."""


def build_context(documents, indices):
    """TODO P2-3: 把 Top-K 文档拼成可供生成模型使用的 context。"""
    raise NotImplementedError


def answer_query(query, documents, embeddings, encoder):
    """TODO P2-4: query embedding -> retrieve -> context。

    第一阶段只返回 context，不急着调用 LLM。
    """
    raise NotImplementedError
