"""Project 02: minimal RAG orchestration."""
from pathlib import Path
import torch
from sentence_transformers import SentenceTransformer, CrossEncoder
from embed import MODEL_NAME, load_documents, encode_documents
from retrieve import cosine_search
from rerank import rerank, RERANKER_MODEL_NAME
from transformers import AutoTokenizer, AutoModelForCausalLM
GENERATOR_MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

def build_context(documents, indices):
    """TODO P2-3: 把 Top-K 文档拼成可供生成模型使用的 context。"""
    selected_texts = []

    for index in indices:
        document = documents[int(index)]
        selected_texts.append(document["text"])
    
    context = "\n\n".join(selected_texts)

    return context


def build_prompt(query, context):
    prompt = "你是一个问答助手。"

    prompt += "\n请根据提供的参考资料回答问题。"

    prompt += "\n如果参考资料不足以请回答，请明确说明。"

    prompt += "\n\n参考资料：\n"

    prompt += context

    prompt += "\n\n问题：\n"

    prompt += query

    prompt += "\n\n回答："

    return prompt


def answer_query(query, documents, embeddings, encoder, reranker):
    """TODO P2-4: query embedding -> retrieve -> context。

    第一阶段只返回 context，不急着调用 LLM。
    """
    query_embedding = encoder.encode(query)

    candidate_indices, candidate_scores = cosine_search(
        query_embedding, 
        embeddings, 
        top_k=5
    )

    reranked_indices, reranked_scores = rerank(
        query,
        documents,
        candidate_indices,
        reranker
    )

    final_indices = reranked_indices[:3]
    
    context = build_context(documents, final_indices)

    return context

def generate_answer(prompt, tokenizer, generator):
    inputs = tokenizer(
        prompt,
        return_tensors="pt"
    )

    device = next(generator.parameters()).device

    inputs = inputs.to(device)

    outputs = generator.generate(
        **inputs,
        max_new_tokens=128
    )

    input_length = inputs["input_ids"].shape[1]

    generate_ids = outputs[0][input_length:]

    answer = tokenizer.decode(
        generate_ids,
        skip_special_tokens=True
    )

    return answer

def main():
    encoder = SentenceTransformer(MODEL_NAME)
    reranker = CrossEncoder(RERANKER_MODEL_NAME)
    query = "RAG是怎么检索相关资料的?"

    base_dir = Path(__file__).resolve().parent

    documents = load_documents(
        base_dir / "data" / "documents.jsonl"
    )

    embeddings = encode_documents(encoder, documents)

    context = answer_query(query, documents, embeddings, encoder, reranker)

    print(f"Query:\n{query}")

    print("\nRetrieved Context:\n")

    print(context)

    prompt = build_prompt(query, context)

    print("\nPrompt:\n")

    print(prompt)

    generator_tokenizer = AutoTokenizer.from_pretrained(
        GENERATOR_MODEL_NAME
    )

    generator = AutoModelForCausalLM.from_pretrained(
        GENERATOR_MODEL_NAME
    )

    answer = generate_answer(
        prompt, 
        generator_tokenizer, 
        generator
    )

    print("\nAnswer:\n")

    print(answer)

if __name__ == "__main__":
    main()