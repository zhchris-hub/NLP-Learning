"""完整 Toy RAGPipeline 验收。

不下载真实模型，检查：
retrieve -> rerank -> context -> generate -> answer + sources
"""

import numpy as np
import torch
from torch import nn

from pipeline import RAGPipeline


class ToyEncoder:
    def encode(
        self,
        query,
        convert_to_numpy=False,
    ):
        assert query == "测试问题"
        assert convert_to_numpy is True

        return np.array(
            [1.0, 0.0],
            dtype=np.float32,
        )


class ToyReranker:
    def predict(self, pairs):
        scores = []

        for _, text in pairs:
            if text == "C":
                score = 0.95
            elif text == "A":
                score = 0.70
            else:
                score = 0.10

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

        return "TOY_CHAT"

    def __call__(
        self,
        text,
        return_tensors=None,
        add_special_tokens=None,
    ):
        assert text == "TOY_CHAT"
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

        return "TOY_ANSWER"


class ToyGenerator(nn.Module):
    def __init__(self):
        super().__init__()

        self.anchor = nn.Parameter(
            torch.zeros(1),
            requires_grad=False,
        )

    def generate(
        self,
        input_ids,
        attention_mask,
        max_new_tokens,
    ):
        assert max_new_tokens == 256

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
    chunks = [
        {
            "chunk_id": "a.txt::0",
            "source": "a.txt",
            "chunk_index": 0,
            "start_char": 0,
            "end_char": 1,
            "text": "A",
        },
        {
            "chunk_id": "b.txt::0",
            "source": "b.txt",
            "chunk_index": 0,
            "start_char": 0,
            "end_char": 1,
            "text": "B",
        },
        {
            "chunk_id": "c.txt::0",
            "source": "c.txt",
            "chunk_index": 0,
            "start_char": 0,
            "end_char": 1,
            "text": "C",
        },
    ]

    embeddings = np.array(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [1.0, 1.0],
        ],
        dtype=np.float32,
    )

    tokenizer = ToyTokenizer()

    pipeline = RAGPipeline(
        encoder=ToyEncoder(),
        chunks=chunks,
        embeddings=embeddings,
        reranker=ToyReranker(),
        tokenizer=tokenizer,
        generator=ToyGenerator(),
    )

    retrieved = pipeline.retrieve(
        "测试问题",
        top_k=3,
    )

    assert [
        item["index"]
        for item in retrieved
    ] == [0, 2, 1]

    reranked = pipeline.rerank(
        "测试问题",
        retrieved,
        top_k=2,
    )

    assert [
        item["chunk_id"]
        for item in reranked
    ] == [
        "c.txt::0",
        "a.txt::0",
    ]

    assert (
        reranked[0]["rerank_score"]
        > reranked[1]["rerank_score"]
    )

    context = pipeline.build_context(
        reranked
    )

    assert "c.txt" in context
    assert "c.txt::0" in context
    assert "C" in context
    assert "a.txt" in context

    generated = pipeline.generate(
        "测试问题",
        context,
    )

    assert generated == "TOY_ANSWER"
    assert tokenizer.decoded_ids == [901, 902]

    result = pipeline.answer(
        "测试问题",
        retrieve_top_k=3,
        final_top_k=2,
    )

    assert result["query"] == "测试问题"
    assert result["answer"] == "TOY_ANSWER"

    assert [
        source["chunk_id"]
        for source in result["sources"]
    ] == [
        "c.txt::0",
        "a.txt::0",
    ]

    assert all(
        "retrieval_score" in source
        for source in result["sources"]
    )

    assert all(
        "rerank_score" in source
        for source in result["sources"]
    )

    print(
        "PASS：retrieve -> rerank -> context -> "
        "generate -> answer + sources 完整 Toy Pipeline 已跑通。"
    )


if __name__ == "__main__":
    main()
