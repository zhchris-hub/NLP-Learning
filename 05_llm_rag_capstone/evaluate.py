"""离线 Evaluation + Error Analysis。

评估拆成两层：
1. Retrieval：Top-K 是否命中人工标注的 expected_sources。
2. Answer：最终 sources 是否命中，并用关键词做最小答案检查。

这是一套透明的教学评测，不是完整语义评测，也不是 LLM-as-a-Judge。
"""

import json
from pathlib import Path


def load_eval_cases(path):
    """读取 eval_cases.jsonl，返回 list[dict]。"""

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f"评测文件不存在: {path}"
        )

    if not path.is_file():
        raise IsADirectoryError(
            f"评测路径不是文件: {path}"
        )

    cases = []

    with open(
        path,
        "r",
        encoding="utf-8",
    ) as f:
        for line in f:
            if not line.strip():
                continue

            cases.append(
                json.loads(line)
            )

    return cases


def evaluate_retrieval(
    cases,
    pipeline,
    top_k=5,
):
    """计算 source-level Hit@K，并保留逐题诊断信息。"""

    if top_k <= 0:
        raise ValueError(
            "top_k 必须大于 0。"
        )

    details = []
    hits = 0

    for case in cases:
        query = case["query"]
        expected_sources = case[
            "expected_sources"
        ]

        results = pipeline.retrieve(
            query,
            top_k=top_k,
        )

        retrieved_sources = []

        for result in results:
            retrieved_sources.append(
                result["source"]
            )

        hit = False

        for source in retrieved_sources:
            if source in expected_sources:
                hit = True
                break

        if hit:
            hits += 1

        details.append(
            {
                "query": query,
                "expected_sources": (
                    expected_sources
                ),
                "retrieved_sources": (
                    retrieved_sources
                ),
                "hit": hit,
            }
        )

    total = len(cases)

    if total == 0:
        hit_rate = 0.0
    else:
        hit_rate = hits / total

    return {
        "total": total,
        "hits": hits,
        "hit_rate": hit_rate,
        "details": details,
    }


def evaluate_answers(
    cases,
    pipeline,
    retrieve_top_k=5,
    final_top_k=3,
):
    """评估完整 RAG 输出，并保留逐题 Error Analysis 信息。"""

    if retrieve_top_k <= 0:
        raise ValueError(
            "retrieve_top_k 必须大于 0。"
        )

    if final_top_k <= 0:
        raise ValueError(
            "final_top_k 必须大于 0。"
        )

    details = []
    passed = 0

    for case in cases:
        query = case["query"]
        expected_sources = case[
            "expected_sources"
        ]
        answer_keywords = case[
            "answer_keywords"
        ]
        should_answer = case[
            "should_answer"
        ]

        result = pipeline.answer(
            query,
            retrieve_top_k=(
                retrieve_top_k
            ),
            final_top_k=final_top_k,
        )

        answer = result["answer"]
        sources = result["sources"]

        returned_sources = []

        for source in sources:
            returned_sources.append(
                source["source"]
            )

        source_hit = False

        for source in returned_sources:
            if source in expected_sources:
                source_hit = True
                break

        keyword_pass = True

        for keyword in answer_keywords:
            if keyword not in answer:
                keyword_pass = False
                break

        passed_case = (
            source_hit
            and keyword_pass
        )

        if passed_case:
            passed += 1

        details.append(
            {
                "query": query,
                "answer": answer,
                "should_answer": (
                    should_answer
                ),
                "expected_sources": (
                    expected_sources
                ),
                "returned_sources": (
                    returned_sources
                ),
                "answer_keywords": (
                    answer_keywords
                ),
                "source_hit": source_hit,
                "keyword_pass": (
                    keyword_pass
                ),
                "passed": passed_case,
            }
        )

    total = len(cases)

    if total == 0:
        pass_rate = 0.0
    else:
        pass_rate = passed / total

    return {
        "total": total,
        "passed": passed,
        "pass_rate": pass_rate,
        "details": details,
    }
