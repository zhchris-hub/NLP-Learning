"""命令行运行真实 Capstone RAG。"""

import argparse
import json

from config import (
    DEFAULT_FINAL_TOP_K,
    DEFAULT_RETRIEVE_TOP_K,
)
from runtime import build_pipeline


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--query",
        default="开发板可以借用多久？",
    )

    parser.add_argument(
        "--retrieve-top-k",
        type=int,
        default=DEFAULT_RETRIEVE_TOP_K,
    )

    parser.add_argument(
        "--final-top-k",
        type=int,
        default=DEFAULT_FINAL_TOP_K,
    )

    parser.add_argument(
        "--no-reranker",
        action="store_true",
    )

    args = parser.parse_args()

    pipeline = build_pipeline(
        use_reranker=not args.no_reranker
    )

    result = pipeline.answer(
        args.query,
        retrieve_top_k=args.retrieve_top_k,
        final_top_k=args.final_top_k,
    )

    print(
        json.dumps(
            result,
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
