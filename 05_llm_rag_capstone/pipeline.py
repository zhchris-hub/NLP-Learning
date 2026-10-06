"""Capstone 在线 RAG Pipeline。

离线阶段已经产出：
    chunks.jsonl
    embeddings.npy

这个类负责在线阶段：
    Query
    -> Retriever
    -> Optional Reranker
    -> Context
    -> Generator
    -> Answer + Sources

注意：
- encoder / chunks / embeddings 是 Retriever 真正需要的数据。
- reranker 可选；没有时保持 Retriever 排序。
- tokenizer / generator 用于最终 LLM 生成。
"""

import numpy as np
import torch


class RAGPipeline:
    def __init__(
        self,
        encoder,
        chunks,
        embeddings,
        reranker=None,
        tokenizer=None,
        generator=None,
    ):
        """保存整条在线 RAG 链反复要使用的对象。

        参数：
            encoder:
                SentenceTransformer 或兼容 encode(...) 的对象。
                用于把用户 Query 编成 query_embedding [d]。

            chunks:
                list[dict]。
                与 embeddings 的行严格一一对应：
                    chunks[i] <-> embeddings[i]

            embeddings:
                numpy.ndarray [N, d]。
                离线 build_index.py 已经计算并保存好的知识库向量。

            reranker:
                CrossEncoder 或兼容 predict(pairs) 的对象。
                可选；为 None 时跳过重排。

            tokenizer:
                Generator 对应的 tokenizer。
                生成阶段需要 apply_chat_template / tokenizer / decode。

            generator:
                最终生成答案的 Causal LM。
                例如 Qwen2.5-Instruct。
        """

        self.encoder = encoder
        self.chunks = chunks
        self.embeddings = np.asarray(embeddings)

        self.reranker = reranker

        self.tokenizer = tokenizer
        self.generator = generator

        # 这里提前检查最重要的数据契约。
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

        # tokenizer / generator 要么一起提供，要么都暂时不提供。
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
        """Query -> Embedding -> Cosine Top-K -> 找回 chunks。

        输入：
            query: str
            top_k: int

        依赖：
            self.encoder
            self.embeddings [N, d]
            self.chunks

        输出：
            results: list[dict]

        每一项建议长这样：
            {
                "index": 7,
                "chunk_id": "...::2",
                "source": "...",
                "chunk_index": 2,
                "start_char": 480,
                "end_char": 780,
                "text": "...",
                "retrieval_score": 0.83,
            }

        注意：
            index 是 chunks / embeddings 中的位置下标，
            不是 chunk_id。
        """

        # TODO 1：
        # 检查 query / top_k。
        #
        # TODO 2：
        # query_embedding = self.encoder.encode(
        #     query,
        #     convert_to_numpy=True,
        # )
        #
        # query_embedding shape -> [d]
        #
        # TODO 3：
        # 用 self.embeddings [N,d] 和 query_embedding [d]
        # 计算 cosine scores [N]。
        #
        # 可以继续沿用之前学过的：
        # norm / dot product / argsort。
        #
        # TODO 4：
        # 取 Top-K index。
        #
        # TODO 5：
        # 根据 index 找回 self.chunks[index]。
        #
        # 不要直接修改原 chunk：
        # result = dict(chunk)
        #
        # 给 result 增加：
        #   index
        #   retrieval_score
        #
        # TODO 6：
        # return results
        if not query.strip():
            raise ValueError("query不能为空")

        if top_k <= 0:
            raise ValueError("top_k 必须大于 0。")

        query_embedding = self.encoder.encode(
            query,
            convert_to_numpy=True,
        )
        
        query_norm = np.linalg.norm(query_embedding)

        embeddings_norm = np.linalg.norm(
            self.embeddings,
            axis=1,
        )

        dot_products = self.embeddings @ query_embedding

        eps = 1e-12
        scores = dot_products / (embeddings_norm * query_norm + eps)

        top_indices = np.argsort(scores)[::-1][:top_k]
        results = []

        for i in top_indices:
            result = dict(self.chunks[i])
            result["index"] = int(i)
            result["retrieval_score"] = float(scores[i])
            results.append(result)

        return results

    def rerank(
        self,
        query,
        results,
        top_k=3,
    ):
        """对 Retriever 结果做 Cross-Encoder 重排。

        输入：
            results:
                retrieve() 返回的 list[dict]

        输出：
            reranked_results:
                list[dict]

        如果 self.reranker is None：
            不重新打分，保持 Retriever 顺序，
            直接返回 results[:top_k]。

        如果存在 reranker：
            构造 [query, result["text"]] pairs，
            调用 predict(pairs)，
            给每项增加 rerank_score，
            再按 rerank_score 从高到低排序。
        """

        # TODO 7：
        # 检查 top_k。
        #
        # TODO 8：
        # 如果 results 为空，直接 return []。
        #
        # TODO 9：
        # 如果 self.reranker is None：
        #     return results[:top_k]
        #
        # TODO 10：
        # 构造 pairs：
        # [
        #     [query, result["text"]],
        #     ...
        # ]
        #
        # TODO 11：
        # scores = self.reranker.predict(pairs)
        #
        # 把 result 复制一份后增加：
        #     "rerank_score": float(score)
        #
        # TODO 12：
        # 按 rerank_score 降序排序，
        # 只保留前 top_k。
        #
        # return reranked_results

        if top_k <= 0:
            raise ValueError("top_k不能那个小于等于0")

        if self.reranker is None:
            return results[:top_k]

        pairs = []

        if not results:
            return results

        for result in results:
            pair = [query, result["text"]]
            pairs.append(pair)

        scores = self.reranker.predict(pairs)

        rerank_results = []

        for result, score in zip(results, scores):

            copied_result = dict(result)

            copied_result["rerank_score"] = float(score)

            rerank_results.append(copied_result)

        def get_score(item):
            return item["rerank_score"]
        
        rerank_results.sort(
            key=get_score,
            reverse=True,
        )

        return rerank_results[:top_k]

    def build_context(
        self,
        results,
    ):
        """把最终证据片段拼成给 LLM 的 Context。

        输入：
            results:
                rerank() 的最终结果。

        输出：
            context: str

        第一版建议把 source / chunk_id 一并写进 Context，
        这样 Generator 能看到证据来源，例如：

            [来源: demo_lab/booking.md | chunk: ...::0]
            文本内容...

            [来源: equipment.txt | chunk: ...::1]
            文本内容...
        """

        # TODO 13：
        # blocks = []
        #
        # 遍历 results，
        # 对每一项组织一个字符串 block：
        #
        # [来源: {source} | chunk: {chunk_id}]
        # {text}
        #
        # TODO 14：
        # 用 "\n\n".join(blocks)
        # 得到 context。
        #
        # return context
        blocks = []

        for result in results:
            block = (
                f"[来源:{result['source']} |"
                f"chunk:{result['chunk_id']}]\n"
                f"{result['text']}"
            )
            blocks.append(block)

        context = "\n\n".join(blocks)

        return context


    def generate(
        self,
        query,
        context,
    ):
        """Context + Query -> Chat Template -> LLM -> Answer。

        依赖：
            self.tokenizer
            self.generator

        数据流：
            query + context
            -> messages
            -> apply_chat_template
            -> tokenizer
            -> input_ids [1,T]
            -> generate
            -> 切掉 Prompt
            -> decode
            -> answer: str
        """
        # TODO 15：
        # 构造 system / user messages。
        #
        # system 建议：
        # - 严格依据参考资料回答
        # - 资料不足则明确说明
        # - 不要自行补充资料外事实
        #
        # user content：
        # "参考资料：\n" + context
        # + "\n\n问题：\n" + query
        #
        # TODO 16：
        # apply_chat_template(...)
        #
        # TODO 17：
        # tokenizer(...)
        #
        # TODO 18：
        # inputs 搬到 generator device。
        #
        # TODO 19：
        # generator.eval()
        # with torch.no_grad():
        #     outputs = self.generator.generate(...)
        #
        # TODO 20：
        # 根据 input_length 切掉 Prompt，
        # decode 新生成 token。
        #
        # return answer
        if (
            self.tokenizer is None
            or self.generator is None
        ):
            raise RuntimeError(
                "当前 Pipeline 没有 tokenizer / generator"
            )

        system_message = {
            "role":"system",
            "content":(
                "你是一个严格基于参考资料回答问题的助手。"
                "严格依据参考资料回答"
                "资料不足则明确说明"
                "不要自行补充资料外事实"
            )
        }

        context_message = {
            "role":"user",
            "content": (
                "参考资料：\n"
                + context
                + "\n\n问题：\n"
                + query
            )
        }
        
        messages = []
        messages.append(system_message)
        messages.append(context_message)

        chat_text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

        inputs = self.tokenizer(
            chat_text,
            return_tensors="pt",
            add_special_tokens=False,
        )

        device = next(self.generator.parameters()).device
        inputs = inputs.to(device)

        self.generator.eval()
        with torch.no_grad():
            outputs = self.generator.generate(
                **inputs,
                max_new_tokens=256,
            )

        input_length = inputs["input_ids"].shape[1]
        generated_ids = outputs[0][input_length:]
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
        """把在线 RAG 整条链串起来。

        最终约定返回：

            {
                "query": "...",
                "answer": "...",
                "sources": [
                    {
                        "chunk_id": "...",
                        "source": "...",
                        "text": "...",
                        "retrieval_score": ...,
                        "rerank_score": ...,   # 有 reranker 时
                    },
                    ...
                ]
            }

        这个返回格式后面的 evaluate.py 和 app.py 都可以直接复用。
        """

        # TODO 21：
        # retrieved = self.retrieve(
        #     query,
        #     top_k=retrieve_top_k,
        # )
        #
        # TODO 22：
        # evidence = self.rerank(
        #     query,
        #     retrieved,
        #     top_k=final_top_k,
        # )
        #
        # TODO 23：
        # context = self.build_context(evidence)
        #
        # TODO 24：
        # answer = self.generate(
        #     query,
        #     context,
        # )
        #
        # TODO 25：
        # 从 evidence 构造 sources。
        #
        # TODO 26：
        # return {
        #     "query": query,
        #     "answer": answer,
        #     "sources": sources,
        # }

        results = self.retrieve(
            query,
            retrieve_top_k,
        )

        evidence = self.rerank(
            query,
            results,
            final_top_k,
        )

        context = self.build_context(
            evidence,
        )

        answer = self.generate(
            query,
            context,
        )

        sources = []

        for result in evidence:
            source = {
                "chunk_id":result["chunk_id"],
                "source":result["source"],
                "text":result["text"],
                "retrieval_score":result[
                    "retrieval_score"
                ],
            }
            
            if "rerank_score" in result:
                source["rerank_score"] = (
                    result["rerank_score"]
                )

            sources.append(source)

        return {
            "query":query,
            "answer":answer,
            "sources":sources,
        }