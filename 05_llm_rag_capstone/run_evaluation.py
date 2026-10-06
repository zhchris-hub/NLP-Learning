"""运行真实 Capstone 离线评估。"""

import json

from config import (
    DEFAULT_FINAL_TOP_K,
    DEFAULT_RETRIEVE_TOP_K,
    EVAL_CASES_PATH,
)
from evaluate import (
    evaluate_answers,
    evaluate_retrieval,
    load_eval_cases,
)
from runtime import build_pipeline


def main():
    cases = load_eval_cases(
        EVAL_CASES_PATH
    )

    pipeline = build_pipeline(
        use_reranker=True
    )

    retrieval_report = evaluate_retrieval(
        cases,
        pipeline,
        top_k=DEFAULT_RETRIEVE_TOP_K,
    )

    answer_report = evaluate_answers(
        cases,
        pipeline,
        retrieve_top_k=DEFAULT_RETRIEVE_TOP_K,
        final_top_k=DEFAULT_FINAL_TOP_K,
    )

    report = {
        "retrieval": retrieval_report,
        "answers": answer_report,
    }

    print(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
        )
    )

    return report


if __name__ == "__main__":
    main()
