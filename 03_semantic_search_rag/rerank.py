"""Project 02: Cross-Encoder reranking.

目标：
Retriever 先快速召回候选文档；
Cross-Encoder 再把 query 与每个候选 document 放在一起打分，
最后按照 relevance score 重新排序。

为什么 Cross-Encoder 通常比 Bi-Encoder / Retriever 排得更精细？
------------------------------------------------------------

1. Bi-Encoder 是“分别编码，再做简单比较”。

   Retriever 的典型流程：

       query
         ↓
       encoder
         ↓
       query_embedding [d]

       document
         ↓
       encoder
         ↓
       document_embedding [d]

       ↓
       cosine(query_embedding, document_embedding)

   可以粗略写成：

       score_bi(q, d) = cosine(f(q), g(d))

   这里 query 和 document 是“分开编码”的。
   document 在被编码成固定向量时，并不知道以后用户会问什么。

   例如同一篇文档可能同时包含：
       - RAG 如何检索；
       - 检索结果如何作为 context；
       - 生成模型如何使用 context。

   但 Bi-Encoder 必须把这些信息都压进同一个固定长度向量。
   无论之后用户问哪个问题，这篇文档的 embedding 通常都是同一个。

   最终真正负责相关性判断的，只是两个固定向量之间的
   cosine / dot product 等简单几何关系。

2. Cross-Encoder 是“query 和 document 联合编码，再直接打相关性分”。

   Cross-Encoder 的输入更像：

       [CLS]
       query tokens
       [SEP]
       document tokens
       [SEP]

   query 与 document 位于同一个 Transformer 输入中，
   因而它们的 token 可以通过 self-attention 直接发生交互。

   这意味着：
       - query 中的词可以直接关注 document 中对应的词；
       - document 的表示可以针对“当前这个 query”动态变化；
       - 模型能更细致地理解否定、实体关系、条件、因果、
         以及“这篇文档是否真的回答了这个问题”。

   它可以粗略写成：

       score_cross(q, d) = Transformer(q, d)

   所以它的相关性打分函数比：

       cosine(f(q), g(d))

   更有表达能力。

3. 一个直观例子。

   Query：
       “RAG 是怎么检索相关资料的？”

   Candidate A：
       “RAG 先检索与问题相关的文档片段，再把它们作为上下文...”

   Candidate B：
       “Attention 中 Query 表示当前要寻找什么，Key 用于匹配...”

   Bi-Encoder 可能认为 Candidate B 也很相关，
   因为它含有“Query / 寻找 / 匹配”等语义信号，
   在 embedding 空间里可能离 query 不远。

   Cross-Encoder 会把 query 和 candidate 放在一起重新判断，
   更容易区分：
       “语义主题上有点像”
   和
       “这篇文档真的在回答这个 query”。

4. 另一个典型优势：否定与关系。

   Query：
       “LoRA 会更新整个大模型的全部参数吗？”

   Candidate A：
       “LoRA 不需要更新整个模型的全部参数，而是训练低秩增量矩阵。”

   Candidate B：
       “Full Fine-tuning 会更新整个模型的全部参数。”

   两篇文档都包含“更新 / 整个模型 / 全部参数”，
   Bi-Encoder 可能都给出较高相似度。

   Cross-Encoder 因为能联合建模 query-document token 关系，
   更容易利用“不需要”“LoRA”“Full Fine-tuning”等关键关系
   做出更细粒度的相关性判断。

5. 所以要记住：

   Bi-Encoder / Retriever：
       快，适合大规模召回；
       但相关性被压缩成“固定向量 + 简单相似度”。

   Cross-Encoder / Reranker：
       慢，但对候选集做 query-aware 的联合建模；
       排序通常更精细。

   注意：Cross-Encoder 并不是数学上保证永远更强。
   实际效果仍取决于模型质量、训练数据、领域和语言匹配等因素。

这一阶段先只完成 rerank()，不要一次把整个 RAG 流程改完。
"""

from pathlib import Path

from sentence_transformers import SentenceTransformer, CrossEncoder

from embed import MODEL_NAME, load_documents, encode_documents
from retrieve import cosine_search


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
    pairs = []

    for index in candidate_indices:
        document = documents[int(index)]

        document_text = document["text"]

        pair = [query, document_text]

        pairs.append(pair)

    scores = reranker.predict(pairs)

    results = []

    for index, score in zip(candidate_indices, scores):
        results.append([int(index), float(score)])

    def get_score(item):
        return item[1]

    results.sort(
        key=get_score,
        reverse=True
    )

    reranked_indices = []
    reranked_scores = []

    for index, score in results:
        reranked_indices.append(index)
        reranked_scores.append(score)

    return reranked_indices, reranked_scores

def main():
    """测试 Retriever -> Cross-Encoder Reranker 的两阶段检索。"""
    reranker = CrossEncoder(RERANKER_MODEL_NAME)
    encoder = SentenceTransformer(MODEL_NAME)

    base_dir = Path(__file__).resolve().parent

    documents = load_documents(
        base_dir/"data"/"documents.jsonl"
    )

    embeddings = encode_documents(
        encoder,
        documents
    )

    query = "RAG是怎么检索相关资料的?"

    query_embedding = encoder.encode(query)

    candidate_indices, candidate_scores = cosine_search(
        query_embedding, 
        embeddings, 
        top_k = 3
    )

    reranked_indices, reranked_scores = rerank(
        query,
        documents,
        candidate_indices,
        reranker
    )

    print(f"\nQuery:\n{query}")

    print("\nRetriever Results:")

    rank = 1

    for index, score in zip(
        candidate_indices,
        candidate_scores
    ):
        document = documents[int(index)]

        print(
            f"{rank}",
            f"score={score:.4f}",
            f"id={document['id']}"
        )

        print(document["text"])

        rank+=1
    print("\nReranker Results:")

    rank = 1

    for index, score in zip(
        reranked_indices,
        reranked_scores
    ):
        document = documents[int(index)]

        print(
            f"{rank}",
            f"score={score:.4f}",
            f"id={document['id']}"
        )

        print(document["text"])

        rank+=1


if __name__ == "__main__":
    main()
