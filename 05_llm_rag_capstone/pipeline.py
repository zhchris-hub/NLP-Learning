"""在线 RAG 核心流程。

离线阶段已经产出：
    chunks.jsonl
    embeddings.npy

在线阶段：
    Query
    -> Retriever
    -> Optional Reranker
    -> Context Builder
    -> Generator
    -> Answer + Sources
"""

import numpy as np
import torch


class RAGPipeline:
    """把检索、重排、上下文构造与生成串成一条在线 RAG 链。"""

    def __init__(
        self,
        encoder,
        chunks,
        embeddings,
        reranker=None,
        tokenizer=None,
        generator=None,
    ):
        self.encoder = encoder
        self.chunks = chunks
        self.embeddings = np.asarray(embeddings)
        self.reranker = reranker
        self.tokenizer = tokenizer
        self.generator = generator

        if not isinstance(self.chunks, list):
            raise TypeError("chunks 必须是 list[dict]。")

        if self.embeddings.ndim != 2:
            raise ValueError(
                "embeddings 必须是二维矩阵 [N, d]。"
            )

        if len(self.chunks) != self.embeddings.shape[0]:
            raise ValueError(
                "chunks 与 embeddings 行数必须一致："
                "chunks[i] 必须对应 embeddings[i]。"
            )

        if (
            (self.tokenizer is None)
            != (self.generator is None)
        ):
            raise ValueError(
                "tokenizer 和 generator 必须同时提供，"
                "或者同时为 None。"
            )

    def retrieve(
        self,
        query,
        top_k=5,
    ):
        """Query -> Embedding -> Cosine Top-K -> chunks。

        返回 list[dict]。每项在原 chunk 元数据基础上增加：
            index: chunks / embeddings 中的行下标
            retrieval_score: cosine similarity
        """

        if not query.strip():
            raise ValueError("query 不能为空。")

        if top_k <= 0:
            raise ValueError("top_k 必须大于 0。")

        query_embedding = self.encoder.encode(
            query,
            convert_to_numpy=True,
        )

        query_norm = np.linalg.norm(
            query_embedding
        )

        embeddings_norm = np.linalg.norm(
            self.embeddings,
            axis=1,
        )

        dot_products = (
            self.embeddings
            @ query_embedding
        )

        eps = 1e-12

        scores = (
            dot_products
            / (
                embeddings_norm
                * query_norm
                + eps
            )
        )

        top_indices = (
            np.argsort(scores)[::-1][:top_k]
        )

        results = []

        for i in top_indices:
            result = dict(
                self.chunks[i]
            )

            result["index"] = int(i)
            result["retrieval_score"] = float(
                scores[i]
            )

            results.append(result)

        return results

    def rerank(
        self,
        query,
        results,
        top_k=3,
    ):
        """使用 Cross-Encoder 对 Retriever 结果重排。

        如果没有 reranker，则保持 Retriever 顺序。
        """

        if top_k <= 0:
            raise ValueError(
                "top_k 必须大于 0。"
            )

        if not results:
            return []

        if self.reranker is None:
            return results[:top_k]

        pairs = []

        for result in results:
            pair = [
                query,
                result["text"],
            ]
            pairs.append(pair)

        scores = self.reranker.predict(
            pairs
        )

        reranked_results = []

        for result, score in zip(
            results,
            scores,
        ):
            copied_result = dict(
                result
            )

            copied_result[
                "rerank_score"
            ] = float(score)

            reranked_results.append(
                copied_result
            )

        def get_score(item):
            return item[
                "rerank_score"
            ]

        reranked_results.sort(
            key=get_score,
            reverse=True,
        )

        return reranked_results[:top_k]

    def build_context(
        self,
        results,
    ):
        """把最终证据片段拼成给 LLM 的 Context 字符串。"""

        blocks = []

        for result in results:
            block = (
                f"[来源: {result['source']} | "
                f"chunk: {result['chunk_id']}]\n"
                f"{result['text']}"
            )

            blocks.append(block)

        return "\n\n".join(blocks)

    def generate(
        self,
        query,
        context,
    ):
        """Context + Query -> Chat Template -> LLM -> Answer。"""

        if (
            self.tokenizer is None
            or self.generator is None
        ):
            raise RuntimeError(
                "当前 Pipeline 没有 "
                "tokenizer / generator。"
            )

        system_message = {
            "role": "system",
            "content": (
                "你是一个严格基于参考资料回答问题的助手。"
                "严格依据参考资料回答。"
                "资料不足则明确说明。"
                "不要自行补充资料外事实。"
            ),
        }

        user_message = {
            "role": "user",
            "content": (
                "参考资料：\n"
                + context
                + "\n\n问题：\n"
                + query
            ),
        }

        messages = [
            system_message,
            user_message,
        ]

        chat_text = (
            self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        )

        inputs = self.tokenizer(
            chat_text,
            return_tensors="pt",
            add_special_tokens=False,
        )

        device = next(
            self.generator.parameters()
        ).device

        inputs = inputs.to(device)

        self.generator.eval()

        with torch.no_grad():
            outputs = (
                self.generator.generate(
                    **inputs,
                    max_new_tokens=256,
                )
            )

        input_length = (
            inputs["input_ids"].shape[1]
        )

        generated_ids = (
            outputs[0][input_length:]
        )

        answer = self.tokenizer.decode(
            generated_ids,
            skip_special_tokens=True,
        )

        return answer

    def answer(
        self,
        query,
        retrieve_top_k=5,
        final_top_k=3,
    ):
        """执行完整在线 RAG，并返回 Answer + structured Sources。"""

        retrieved = self.retrieve(
            query,
            top_k=retrieve_top_k,
        )

        evidence = self.rerank(
            query,
            retrieved,
            top_k=final_top_k,
        )

        context = self.build_context(
            evidence
        )

        answer = self.generate(
            query,
            context,
        )

        sources = []

        for result in evidence:
            source = {
                "chunk_id": result[
                    "chunk_id"
                ],
                "source": result[
                    "source"
                ],
                "text": result[
                    "text"
                ],
                "retrieval_score": result[
                    "retrieval_score"
                ],
            }

            if "rerank_score" in result:
                source[
                    "rerank_score"
                ] = result[
                    "rerank_score"
                ]

            sources.append(source)

        return {
            "query": query,
            "answer": answer,
            "sources": sources,
        }
