"""RAG 重建 · 后半段 + 全链路检查。

不下载真实 SentenceTransformer / CrossEncoder / Qwen。
使用 Toy 组件验证：
- build_context
- answer_query
- build_messages
- generate_answer
- 前三关与后半段能否串成完整 RAG
"""

import numpy as np
import torch
from torch import nn

from embed import encode_documents
from rag import (
    answer_query,
    build_context,
    build_messages,
    generate_answer,
)


class ToyEncoder:
    def encode(self, texts):
        # Query 单独编码。
        if isinstance(texts, str):
            return np.array(
                [1.0, 0.0],
                dtype=np.float32,
            )

        # 文档批量编码。
        return np.array(
            [
                [1.0, 0.0],    # doc 0
                [0.0, 1.0],    # doc 1
                [0.9, 0.1],    # doc 2
                [-1.0, 0.0],   # doc 3
                [0.8, 0.2],    # doc 4
            ],
            dtype=np.float32,
        )


class ToyReranker:
    def __init__(self):
        self.received_pairs = None

    def predict(self, pairs):
        self.received_pairs = pairs

        scores = []

        for _, document_text in pairs:
            if "RAG" in document_text:
                score = 0.95
            elif "Retriever" in document_text:
                score = 0.85
            elif "余弦" in document_text:
                score = 0.75
            elif "LoRA" in document_text:
                score = 0.10
            else:
                score = -0.50

            scores.append(score)

        return np.array(
            scores,
            dtype=np.float32,
        )


class ToyBatch(dict):
    def to(self, device):
        for key, value in self.items():
            self[key] = value.to(device)

        return self


class ToyTokenizer:
    def __init__(self):
        self.received_messages = None
        self.received_chat_text = None
        self.decoded_ids = None

    def apply_chat_template(
        self,
        messages,
        tokenize=False,
        add_generation_prompt=False,
    ):
        self.received_messages = messages

        assert tokenize is False
        assert add_generation_prompt is True

        return "TOY_CHAT_TEXT"

    def __call__(
        self,
        text,
        return_tensors=None,
        add_special_tokens=None,
    ):
        self.received_chat_text = text

        assert text == "TOY_CHAT_TEXT"
        assert return_tensors == "pt"
        assert add_special_tokens is False

        return ToyBatch(
            {
                "input_ids": torch.tensor(
                    [[10, 11, 12]],
                    dtype=torch.long,
                ),
                "attention_mask": torch.tensor(
                    [[1, 1, 1]],
                    dtype=torch.long,
                ),
            }
        )

    def decode(
        self,
        token_ids,
        skip_special_tokens=False,
    ):
        self.decoded_ids = token_ids.tolist()

        assert skip_special_tokens is True

        if self.decoded_ids == [901, 902]:
            return "这是一个测试答案。"

        return "UNEXPECTED"


class ToyGenerator(nn.Module):
    def __init__(self):
        super().__init__()

        self.anchor = nn.Parameter(
            torch.zeros(1),
            requires_grad=False,
        )

        self.received_input_ids = None
        self.received_attention_mask = None
        self.received_max_new_tokens = None

    def generate(
        self,
        input_ids,
        attention_mask,
        max_new_tokens,
    ):
        self.received_input_ids = input_ids
        self.received_attention_mask = attention_mask
        self.received_max_new_tokens = max_new_tokens

        new_tokens = torch.tensor(
            [[901, 902]],
            dtype=torch.long,
            device=input_ids.device,
        )

        return torch.cat(
            [input_ids, new_tokens],
            dim=1,
        )


def main():
    query = "RAG 是怎么工作的？"

    documents = [
        {
            "id": 101,
            "text": "RAG 会先检索外部资料，再把资料交给生成模型。",
        },
        {
            "id": 205,
            "text": "LoRA 是一种参数高效微调方法。",
        },
        {
            "id": 309,
            "text": "Retriever 会从文档集合中召回候选。",
        },
        {
            "id": 412,
            "text": "BERT 是 Encoder-only Transformer。",
        },
        {
            "id": 518,
            "text": "向量检索可以使用余弦相似度比较语义向量。",
        },
    ]

    encoder = ToyEncoder()
    reranker = ToyReranker()

    document_embeddings = encode_documents(
        encoder,
        documents,
    )

    assert document_embeddings.shape == (5, 2)

    # 先单独检查 build_context。
    context_direct = build_context(
        documents,
        [0, 2, 4],
    )

    expected_context = (
        documents[0]["text"]
        + "\n\n"
        + documents[2]["text"]
        + "\n\n"
        + documents[4]["text"]
    )

    assert context_direct == expected_context

    # 再检查 Retriever -> Reranker -> Context。
    context = answer_query(
        query,
        documents,
        document_embeddings,
        encoder,
        reranker,
    )

    print("context:")
    print(context)

    assert context == expected_context

    # 检查 messages。
    messages = build_messages(
        query,
        context,
    )

    print("\nmessages:")
    print(messages)

    assert isinstance(messages, list)
    assert len(messages) == 2

    assert messages[0]["role"] == "system"
    assert messages[1]["role"] == "user"

    assert context in messages[1]["content"]
    assert query in messages[1]["content"]

    # 检查 Chat Template -> Tokenizer -> Generate -> Decode。
    tokenizer = ToyTokenizer()
    generator = ToyGenerator()

    answer = generate_answer(
        messages,
        tokenizer,
        generator,
    )

    print("\nanswer:")
    print(answer)

    assert tokenizer.received_messages == messages
    assert tokenizer.received_chat_text == "TOY_CHAT_TEXT"

    assert generator.received_input_ids.shape == (1, 3)
    assert generator.received_attention_mask.shape == (1, 3)
    assert generator.received_max_new_tokens == 256

    # generate() 返回 [原 Prompt 3 tokens + 新 token 2 个]，
    # generate_answer() 应切掉 Prompt，只 decode [901, 902]。
    assert tokenizer.decoded_ids == [901, 902]
    assert answer == "这是一个测试答案。"

    print(
        "\nPASS：Embedding -> Retriever -> Reranker -> "
        "Context -> Messages -> Chat Template -> Generate -> Answer "
        "完整 Toy RAG 已跑通。"
    )

    print(
        "最后可运行 rag.py 的真实模型 main()，"
        "验证 SentenceTransformer + CrossEncoder + Qwen 全链路。"
    )


if __name__ == "__main__":
    main()
