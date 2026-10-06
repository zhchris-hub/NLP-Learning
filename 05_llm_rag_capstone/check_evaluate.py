"""Evaluation 快速检查：不下载真实模型。"""

from evaluate import (
    evaluate_answers,
    evaluate_retrieval,
)


class ToyPipeline:
    def retrieve(
        self,
        query,
        top_k=5,
    ):
        table = {
            "q1": [
                {"source": "a.md"},
                {"source": "x.md"},
            ],
            "q2": [
                {"source": "x.md"},
                {"source": "y.md"},
            ],
        }

        return table[query][:top_k]

    def answer(
        self,
        query,
        retrieve_top_k=5,
        final_top_k=3,
    ):
        if query == "q1":
            return {
                "query": "q1",
                "answer": "答案包含关键字 K1。",
                "sources": [
                    {
                        "source": "a.md",
                        "chunk_id": "a.md::0",
                        "text": "A",
                        "retrieval_score": 0.9,
                    }
                ],
            }

        return {
            "query": "q2",
            "answer": "这个回答缺少要求内容。",
            "sources": [
                {
                    "source": "x.md",
                    "chunk_id": "x.md::0",
                    "text": "X",
                    "retrieval_score": 0.8,
                }
            ],
        }


def main():
    cases = [
        {
            "query": "q1",
            "expected_sources": ["a.md"],
            "answer_keywords": ["K1"],
            "should_answer": True,
        },
        {
            "query": "q2",
            "expected_sources": ["b.md"],
            "answer_keywords": ["资料不足"],
            "should_answer": False,
        },
    ]

    pipeline = ToyPipeline()

    retrieval_report = evaluate_retrieval(
        cases,
        pipeline,
        top_k=2,
    )

    assert retrieval_report["total"] == 2
    assert retrieval_report["hits"] == 1
    assert retrieval_report["hit_rate"] == 0.5
    assert retrieval_report["details"][0]["hit"] is True
    assert retrieval_report["details"][1]["hit"] is False

    answer_report = evaluate_answers(
        cases,
        pipeline,
        retrieve_top_k=2,
        final_top_k=1,
    )

    assert answer_report["total"] == 2
    assert answer_report["passed"] == 1
    assert answer_report["pass_rate"] == 0.5

    first = answer_report["details"][0]
    second = answer_report["details"][1]

    assert first["source_hit"] is True
    assert first["keyword_pass"] is True
    assert first["passed"] is True

    assert second["source_hit"] is False
    assert second["keyword_pass"] is False
    assert second["passed"] is False

    print(
        "PASS：Retrieval Hit@K + "
        "Answer 最小自动评估 + Error Analysis 已跑通。"
    )


if __name__ == "__main__":
    main()
