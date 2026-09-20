"""Project 02: Cross-Encoder reranking.

目标：
Retriever 先快速召回候选文档；
Cross-Encoder 再把 query 与每个候选 document 放在一起打分，
最后按照 relevance score 重新排序。

这一阶段先只完成 rerank()，不要一次把整个 RAG 流程改完。
"""

from sentence_transformers import CrossEncoder


RERANKER_MODEL_NAME = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"


def rerank(query, documents, candidate_indices, reranker):
    """TODO P2-5: 对 Retriever 返回的候选文档做 Cross-Encoder 重排。

    输入：
        query:
            str
            用户查询文本。

        documents:
            list[dict]
            原始文档列表，例如：
            {"id": 4, "text": "RAG 先检索..."}

        candidate_indices:
            Retriever 返回的候选文档 index。
            注意：这里是 documents / document_embeddings 的位置下标，
            不是 document["id"]。

        reranker:
            sentence_transformers.CrossEncoder 实例。

    目标流程：
        candidate_indices
            ↓
        找回候选 document text
            ↓
        构造 [query, document] pairs
            ↓
        reranker.predict(pairs)
            ↓
        relevance scores
            ↓
        按 score 从高到低重新排序
            ↓
        返回 reranked_indices, reranked_scores

    暂时不要在这里做 Retriever，也不要 build_context。
    这个函数只负责“候选集重排”。
    """
    raise NotImplementedError


def main():
    """等 rerank() 完成后，再写最小测试。"""
    reranker = CrossEncoder(RERANKER_MODEL_NAME)

    print("Reranker loaded.")
    print("TODO P2-5: implement rerank()")


if __name__ == "__main__":
    main()
