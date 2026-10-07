"""运行所有不需要下载真实模型的 Capstone 快速检查。"""

import subprocess
import sys
from pathlib import Path


BASE_DIR = Path(
    __file__
).resolve().parent

CHECKS = [
    "check_ingest.py",
    "check_indexing.py",
    "check_pipeline.py",
    "check_pipeline_full.py",
    "check_evaluate.py",
]


def main():
    for filename in CHECKS:
        path = BASE_DIR / filename

        print(
            f"\n=== Running {filename} ==="
        )

        subprocess.run(
            [
                sys.executable,
                str(path),
            ],
            check=True,
        )

    print(
        "\nPASS：全部 Capstone "
        "Toy / offline checks 已通过。"
    )


if __name__ == "__main__":
    main()
