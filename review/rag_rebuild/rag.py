"""RAG 重建 · 后半段 + 最终总入口。

前三关已经完成：
    Documents -> Embeddings
    -> Cosine Retriever
    -> Cross-Encoder Reranker

这一文件继续完成：
    Reranked Documents
    -> Context
    -> Messages
    -> Chat Template
    -> Qwen Generator
    -> Answer

最后 main() 把整个 RAG 串起来。
"""

from pathlib import Path
from pyexpat.errors import messages

import torch
from sentence_transformers import (
    CrossEncoder,
    SentenceTransformer,
) 
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
)

from embed import (
    MODEL_NAME,
    encode_documents,
    load_documents,
)
from rerank import (
    RERANKER_MODEL_NAME,
    rerank,
)
from retrieve import cosine_search


GENERATOR_MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"


def build_context(
    documents,
    indices,
):
    """把最终选中的多篇文档拼成一个 context: str。

    输入：
        documents: list[dict]
        indices: 文档位置 index 的序列

    输出：
        context: str

    数据流：
        indices
        -> documents[index]["text"]
        -> selected_texts: list[str]
        -> "\n\n".join(...)
        -> context: str
    """

    # TODO 1：
    # selected_texts = []
    #
    # TODO 2：
    # 遍历 indices：
    #   documents[int(index)] -> document
    #   document["text"] -> str
    #   加入 selected_texts
    #
    # TODO 3：
    # 用 "\n\n".join(selected_texts)
    # 拼成一个 context 字符串。
    #
    # TODO 4：
    # return context

    selected_texts = []

    for index in indices:
        selected_texts.append(documents[int(index)]["text"])

    context = "\n\n".join(selected_texts)

    return context

def answer_query(
    query,
    documents,
    embeddings,
    encoder,
    reranker,
):
    """完成 Retriever -> Reranker -> Final Context。

    固定策略：
        Query -> embedding [d]
        Retriever Top-5
        Cross-Encoder Rerank
        Final Top-3
        Context
    """

    # TODO 5：
    # query: str
    # -> encoder.encode(query)
    # -> query_embedding [d]
    query_embedding = encoder.encode(
        query
    )
    # TODO 6：
    # 调用 cosine_search(
    #     query_embedding,
    #     embeddings,
    #     top_k=5,
    # )
    #
    # 得到：
    # candidate_indices
    # candidate_scores

    top_indices , top_scores = cosine_search(
        query_embedding=query_embedding,
        document_embeddings=embeddings,
        top_k=5
    )

    # TODO 7：
    # 调用 rerank(
    #     query,
    #     documents,
    #     candidate_indices,
    #     reranker,
    # )
    #
    # 得到：
    # reranked_indices
    # reranked_scores

    reranked_indices, reranked_scores = rerank(
        query,
        documents,
        top_indices,
        reranker
    )

    # TODO 8：
    # 只取重排后的前三篇：
    # final_indices = ...

    last_indices = reranked_indices[:3]

    # TODO 9：
    # 调用 build_context(...)
    # 然后 return context。
    #
    # candidate_scores / reranked_scores
    # 当前不需要参与后续计算，但可以保留变量帮助理解。

    context = build_context(
        documents,
        last_indices,
    )

    return context


def build_messages(
    query,
    context,
):
    """把 Context + Query 组织成 Chat/Instruct messages。

    输出：
        messages: list[dict]

    目标结构：
        [
            {"role": "system", "content": "..."},
            {"role": "user", "content": "..."},
        ]

    user content 需要同时包含：
        参考资料：context
        问题：query
    """

    # TODO 10：
    # 创建 system_message。
    #
    # 建议规则：
    # - 严格依据参考资料回答
    # - 不要用模型自身知识补充资料没有提供的事实
    # - 资料不足时明确说资料不足
    # - 回答简洁
    system_message = {
        "role":"system",
        "content":(
            "你是一个严格基于参考资料回答问题的助手。"
            "你的回答中的每一项事实都必须能从参考资料中直接得到。"
            "不要使用你自身已有的知识补充参考资料。"
            "如果参考资料没有说明某个术语的全称、定义、来源或背景，就不要自行解释。"
            "只回答用户实际询问的内容，不要额外介绍背景知识。"
            "如果资料不足以回答，请直接回答“参考资料不足以回答该问题”。"
            "请用两到三句话简洁回答。"
        )
    }

    # TODO 11：
    # 创建 user_message。
    #
    # content 中拼入：
    # "参考资料：\n"
    # + context
    # + "\n\n问题：\n"
    # + query  
    user_message = {
        "role":"user",
        "content":(
            "参考资料：\n"
            + context
            + "\n\n问题：\n"
            + query
        )
    }

    # TODO 12：
    # 把两个 message 放入 list，
    # return messages。
    messages = []

    messages.append(system_message)
    messages.append(user_message)

    return messages


def generate_answer(
    messages,
    tokenizer,
    generator,
):
    """把 messages 转成模型输入，并生成 answer: str。

    数据流：
        messages: list[dict]
        -> apply_chat_template()
        -> chat_text: str
        -> tokenizer()
        -> input_ids: Tensor [1, T]
        -> generator.generate()
        -> outputs: Tensor [1, T + new]
        -> 切掉前 T 个 Prompt tokens
        -> decode()
        -> answer: str
    """

    # TODO 13：
    # tokenizer.apply_chat_template(
    #     messages,
    #     tokenize=False,
    #     add_generation_prompt=True,
    # )
    #
    # 得到 chat_text: str。

    chat_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    # TODO 14：
    # tokenizer(
    #     chat_text,
    #     return_tensors="pt",
    #     add_special_tokens=False,
    # )
    #
    # 得到 inputs。

    inputs = tokenizer(
        chat_text,
        return_tensors="pt",
        add_special_tokens=False
    )

    # TODO 15：
    # device = next(generator.parameters()).device
    # 把 inputs 搬到 device。
    
    device = next(generator.parameters()).device
    inputs = inputs.to(device)

    # TODO 16：
    # generator.eval()
    #
    # with torch.no_grad():
    #     generator.generate(
    #         **inputs,
    #         max_new_tokens=256,
    #     )
    #
    # 得到 outputs。

    generator.eval()

    with torch.no_grad():
        outputs = generator.generate(
            **inputs,
            max_new_tokens=256
        )

    # TODO 17：
    # input_length = inputs["input_ids"].shape[1]
    #
    # outputs[0] 是第 0 条生成序列；
    # [input_length:] 切掉原 Prompt，
    # 只保留新生成 token。

    input_length = inputs["input_ids"].shape[1]
    generated_ids = outputs[0][input_length:]

    # TODO 18：
    # tokenizer.decode(
    #     generated_ids,
    #     skip_special_tokens=True,
    # )
    #
    # return answer。
    answer = tokenizer.decode(
        generated_ids,
        skip_special_tokens=True
    )

    return answer

def main():
    """真实模型版本的完整 RAG 总入口。"""

    # TODO 19：
    # 创建：
    # encoder = SentenceTransformer(MODEL_NAME)
    # reranker = CrossEncoder(RERANKER_MODEL_NAME)
    encoder = SentenceTransformer.from_pretrained(
        MODEL_NAME
    )

    reranker = CrossEncoder.from_pretrained(
        RERANKER_MODEL_NAME
    )

    # TODO 20：
    # 设置 query。
    # 推荐继续使用：
    # "RAG是怎么检索相关资料的?"
    query = "RAG是怎么检索相关资料的"
    # TODO 21：
    # base_dir = Path(__file__).resolve().parent
    #
    # 调用 load_documents(
    #     base_dir / "data" / "documents.jsonl"
    # )
    base_dir = Path(__file__).resolve().parent
    documents = load_documents(
        base_dir / "data" / "documents.jsonl"
    )

    # TODO 22：
    # encode_documents(
    #     encoder,
    #     documents,
    # )
    #
    # 得到 document_embeddings [N, d]。

    document_embeddings = encode_documents(
        encoder,
        documents
    )

    # TODO 23：
    # answer_query(...)
    # 得到 context: str。

    context = answer_query(
        query,
        documents,
        document_embeddings,
        encoder,
        reranker
    )

    # TODO 24：
    # build_messages(...)
    # 得到 messages: list[dict]。
    messages = build_messages(
        query,
        context
    )
    # TODO 25：
    # 加载：
    # AutoTokenizer.from_pretrained(GENERATOR_MODEL_NAME)
    # AutoModelForCausalLM.from_pretrained(GENERATOR_MODEL_NAME)

    tokenizer = AutoTokenizer.from_pretrained(
        GENERATOR_MODEL_NAME
    )

    generator = AutoModelForCausalLM.from_pretrained(
        GENERATOR_MODEL_NAME
    )

    # TODO 26：
    # generate_answer(...)
    # 得到 answer: str。

    answer = generate_answer(
        messages,
        tokenizer=tokenizer,
        generator=generator
    )

    # TODO 27：
    # 打印 query / context / answer。

    print("query:",query)
    print("context:",context)
    print("answer:",answer)

if __name__ == "__main__":
    main()
