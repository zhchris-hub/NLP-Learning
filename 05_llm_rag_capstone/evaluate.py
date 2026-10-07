"""Capstone 第三阶段：离线 Evaluation + Error Analysis。

这套评估故意保持简单透明：
1. Retrieval：看 Top-K 是否命中人工标注的 expected_sources。
2. Answer：看最终 sources 是否命中，并用少量关键词做最小自动检查。

它不是完整的语义评测，也不是 LLM-as-a-Judge。
目标是先建立“固定评测集 -> 指标 -> 失败案例”的工程习惯。
"""

import json
from pathlib import Path
from unittest import result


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
    """评估 Retrieval source Hit@K。

    每个 case 至少包含：
        {
            "query": "...",
            "expected_sources": ["a.md", ...]
        }

    对每个 query：
        results = pipeline.retrieve(query, top_k)

    如果 retrieved sources 中至少有一个属于 expected_sources：
        hit = True

    返回：
        {
            "total": ...,
            "hits": ...,
            "hit_rate": ...,
            "details": [...]
        }

    details 每项建议包含：
        query
        expected_sources
        retrieved_sources
        hit
    """

    # TODO 1：
    # 检查 top_k > 0。
    #
    # TODO 2：
    # details = []
    # hits = 0
    #
    # TODO 3：
    # 遍历 cases：
    #   query = case["query"]
    #   expected_sources = case["expected_sources"]
    #
    #   results = pipeline.retrieve(
    #       query,
    #       top_k=top_k,
    #   )
    #
    #   retrieved_sources =
    #       [result["source"] for result in results]
    #
    # TODO 4：
    # hit：
    # retrieved_sources 中只要有一个 source
    # 出现在 expected_sources，就算命中。
    #
    # TODO 5：
    # 累计 hits，并把该 case 的诊断信息放入 details。
    #
    # TODO 6：
    # total = len(cases)
    # hit_rate = hits / total
    # 空 cases 时 hit_rate = 0.0
    #
    # return report

    if top_k <= 0:
        raise ValueError(
            f"top_k不能小于或等于0"
        )
    
    details = []
    hits = 0

    for case in cases: 
        query = case["query"]
        expected_sources = case["expected_sources"]

        results = pipeline.retrieve(
            query,
            top_k=top_k,
        )

        retrieved_sources = [result["source"] for result in results]

        hit = False

        for retrieved_source in retrieved_sources:
            
            if retrieved_source in expected_sources:
                 hit = True
                 break
            
        if hit:
            hits += 1
        
        detail = {
            "query":query,
            "expected_sources":expected_sources,
            "retrieved_sources":retrieved_sources,
            "hit":hit,
        }

        details.append(detail)

    total = len(cases)

    if total == 0:
        hit_rate = 0
    else:
        hit_rate = hits / len(cases) 

    report = {
        "total":total,
        "hits":hits,
        "hit_rate":hit_rate,
        "details":details
    }

    return report



def evaluate_answers(
    cases,
    pipeline,
    retrieve_top_k=5,
    final_top_k=3,
):
    """做一个透明的最小答案评估。"""

    if retrieve_top_k <= 0:
        raise ValueError(
            "retrieve_top_k 必须大于 0"
        )

    if final_top_k <= 0:
        raise ValueError(
            "final_top_k 必须大于 0"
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

        # -------------------------
        # 1. 跑完整 RAG
        # -------------------------

        result = pipeline.answer(
            query,
            retrieve_top_k=retrieve_top_k,
            final_top_k=final_top_k,
        )

        # pipeline.answer() 返回：
        #
        # {
        #     "query": ...,
        #     "answer": ...,
        #     "sources": [...]
        # }

        answer = result["answer"]

        sources = result["sources"]

        # -------------------------
        # 2. 提取最终证据来源
        # -------------------------

        returned_sources = []

        for source in sources:
            returned_sources.append(
                source["source"]
            )

        # -------------------------
        # 3. 检查来源是否正确
        # -------------------------

        source_hit = False

        for source in returned_sources:

            if source in expected_sources:
                source_hit = True
                break

        # -------------------------
        # 4. 检查答案关键词
        # -------------------------

        keyword_pass = True

        for keyword in answer_keywords:

            if keyword not in answer:
                keyword_pass = False
                break

        # -------------------------
        # 5. 判断这一道题整体是否通过
        # -------------------------

        passed_case = (
            source_hit
            and keyword_pass
        )

        if passed_case:
            passed += 1

        # -------------------------
        # 6. 保存这一题的详细信息
        # -------------------------

        detail = {
            "query": query,
            "answer": answer,
            "should_answer": should_answer,
            "expected_sources": expected_sources,
            "returned_sources": returned_sources,
            "answer_keywords": answer_keywords,
            "source_hit": source_hit,
            "keyword_pass": keyword_pass,
            "passed": passed_case,
        }

        details.append(detail)

    # -------------------------
    # 7. 总体指标
    # -------------------------

    total = len(cases)

    if total == 0:
        pass_rate = 0.0
    else:
        pass_rate = passed / total

    report = {
        "total": total,
        "passed": passed,
        "pass_rate": pass_rate,
        "details": details,
    }

    return report