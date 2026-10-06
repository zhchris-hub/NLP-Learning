"""Capstone 第三阶段：离线 Evaluation + Error Analysis。

这套评估故意保持简单透明：
1. Retrieval：看 Top-K 是否命中人工标注的 expected_sources。
2. Answer：看最终 sources 是否命中，并用少量关键词做最小自动检查。

它不是完整的语义评测，也不是 LLM-as-a-Judge。
目标是先建立“固定评测集 -> 指标 -> 失败案例”的工程习惯。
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

    raise NotImplementedError(
        "TODO：完成 Retrieval Hit@K 评估。"
    )


def evaluate_answers(
    cases,
    pipeline,
    retrieve_top_k=5,
    final_top_k=3,
):
    """做一个透明的最小答案评估。

    case 额外包含：
        answer_keywords: list[str]
        should_answer: bool

    当前自动规则：
    1. result["sources"] 至少命中一个 expected_source；
    2. answer_keywords 中的每个关键词都出现在 answer 中。

    对不可回答问题，测试数据会把“资料不足”
    放进 answer_keywords。

    返回：
        {
            "total": ...,
            "passed": ...,
            "pass_rate": ...,
            "details": [...]
        }

    details 应保留失败原因，方便人工 Error Analysis。
    """

    # TODO 7：
    # 检查 retrieve_top_k / final_top_k > 0。
    #
    # TODO 8：
    # 遍历 cases：
    #   result = pipeline.answer(...)
    #
    #   answer = result["answer"]
    #   returned_sources =
    #       [item["source"] for item in result["sources"]]
    #
    # TODO 9：
    # source_hit：
    # returned_sources 是否命中 expected_sources。
    #
    # TODO 10：
    # keyword_pass：
    # answer_keywords 中的所有关键词
    # 是否都出现在 answer 中。
    #
    # TODO 11：
    # passed_case = source_hit and keyword_pass
    #
    # details 中保留：
    # query
    # answer
    # should_answer
    # expected_sources
    # returned_sources
    # answer_keywords
    # source_hit
    # keyword_pass
    # passed
    #
    # TODO 12：
    # 统计 total / passed / pass_rate，
    # 空 cases 时 pass_rate = 0.0。
    #
    # return report

    raise NotImplementedError(
        "TODO：完成最小答案评估与错误案例记录。"
    )
