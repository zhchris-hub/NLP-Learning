"""Project 02: complete minimal RAG pipeline.

主链路：
    Query
      -> Bi-Encoder Retriever
      -> Top-5 candidates
      -> Cross-Encoder Reranker
      -> Final Top-3
      -> Context
      -> messages
      -> Chat Template
      -> Qwen Generator
      -> Answer
"""

from pathlib import Path

from sentence_transformers import CrossEncoder, SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer

from embed import MODEL_NAME, encode_documents, load_documents
from rerank import RERANKER_MODEL_NAME, rerank
from retrieve import cosine_search


GENERATOR_MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"


def build_context(documents, indices):
    """根据最终文档 index，把多篇文档拼成一个 Context 字符串。"""
    selected_texts = []

    for index in indices:
        document = documents[int(index)]
        selected_texts.append(document["text"])

    context = "\n\n".join(selected_texts)

    return context


def answer_query(query, documents, embeddings, encoder, reranker):
    """完成 Retriever -> Reranker -> Context。

    当前策略：
        Retriever Top-5
            ↓
        Cross-Encoder Rerank
            ↓
        Final Top-3
            ↓
        Context
    """

    # Query: str -> numpy.ndarray [d]
    query_embedding = encoder.encode(query)

    # 第一阶段强调召回：先多取 5 篇候选。
    candidate_indices, candidate_scores = cosine_search(
        query_embedding,
        embeddings,
        top_k=5
    )

    # 第二阶段强调精排：对 5 篇候选重新打 relevance score。
    reranked_indices, reranked_scores = rerank(
        query,
        documents,
        candidate_indices,
        reranker
    )

    # 最终只把重排后的前三篇送进 Context。
    final_indices = reranked_indices[:3]

    context = build_context(
        documents,
        final_indices
    )

    # candidate_scores / reranked_scores 当前主链不打印，
    # 但保留变量名可以帮助理解两阶段检索分别产生了分数。
    return context


def build_messages(query, context):
    """把 RAG Context + Query 组织成 Chat/Instruct 模型的对话结构。

    返回：
        messages: list[dict]

    system:
        定义模型应该遵守的回答规则。

    user:
        提供本次 Retrieved Context 与具体 Query。
    """

    messages = []

    system_message = {
        "role": "system",
        "content": (
            "你是一个严格基于参考资料回答问题的助手。"
            "你的回答中的每一项事实都必须能从参考资料中直接得到。"
            "不要使用你自身已有的知识补充参考资料。"
            "如果参考资料没有说明某个术语的全称、定义、来源或背景，就不要自行解释。"
            "只回答用户实际询问的内容，不要额外介绍背景知识。"
            "如果资料不足以回答，请直接回答“参考资料不足以回答该问题”。"
            "请用两到三句话简洁回答。"
        )
    }

    user_message = {
        "role": "user",
        "content": (
            "参考资料：\n"
            + context
            + "\n\n问题：\n"
            + query
        )
    }

    messages.append(system_message)
    messages.append(user_message)

    return messages


def generate_answer(messages, tokenizer, generator):
    """把 messages 转成模型输入并生成最终自然语言回答。

    数据流：
        messages: list[dict]
            ↓ apply_chat_template
        chat_text: str
            ↓ tokenizer
        input_ids: Tensor [1, T]
            ↓ generate
        outputs: Tensor [1, T + new]
            ↓ 切掉前 T 个输入 tokens
        generated_ids: Tensor [new]
            ↓ decode
        answer: str
    """

    # Chat Template 把 system/user 的逻辑结构转换成
    # Qwen 训练时熟悉的聊天文本格式。
    chat_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    # Chat Template 已经放入模型所需的聊天特殊标记，
    # 因此这里不再额外添加普通 special tokens。
    inputs = tokenizer(
        chat_text,
        return_tensors="pt",
        add_special_tokens=False
    )

    # 输入需要和生成模型位于同一 device。
    device = next(generator.parameters()).device
    inputs = inputs.to(device)

    outputs = generator.generate(
        **inputs,
        max_new_tokens=256
    )

    # generate() 返回“原输入 + 新生成 tokens”。
    # 先记录原 Prompt 的 token 数量 T。
    input_length = inputs["input_ids"].shape[1]

    # outputs[0]：取 batch 中第 0 条生成结果。
    # [input_length:]：切掉前面的原输入，只留下新生成部分。
    generated_ids = outputs[0][input_length:]

    answer = tokenizer.decode(
        generated_ids,
        skip_special_tokens=True
    )

    return answer


def main():
    # 三个模型各司其职：
    # encoder   -> Bi-Encoder Retriever
    # reranker  -> Cross-Encoder Reranker
    # generator -> 最终自然语言生成
    encoder = SentenceTransformer(MODEL_NAME)
    reranker = CrossEncoder(RERANKER_MODEL_NAME)

    query = "RAG是怎么检索相关资料的?"

    base_dir = Path(__file__).resolve().parent

    documents = load_documents(
        base_dir / "data" / "documents.jsonl"
    )

    document_embeddings = encode_documents(
        encoder,
        documents
    )

    context = answer_query(
        query,
        documents,
        document_embeddings,
        encoder,
        reranker
    )

    messages = build_messages(
        query,
        context
    )

    generator_tokenizer = AutoTokenizer.from_pretrained(
        GENERATOR_MODEL_NAME
    )

    generator = AutoModelForCausalLM.from_pretrained(
        GENERATOR_MODEL_NAME
    )

    answer = generate_answer(
        messages,
        generator_tokenizer,
        generator
    )

    print(f"Query:\n{query}")

    print("\nRetrieved Context:\n")
    print(context)

    print("\nAnswer:\n")
    print(answer)


if __name__ == "__main__":
    main()
