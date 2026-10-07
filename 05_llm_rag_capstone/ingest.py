"""文档入库：读取 TXT / Markdown -> 带来源的字符切块 -> JSONL。"""

import json
from pathlib import Path


def load_documents(input_dir):
    """递归读取受信任目录中的 UTF-8 TXT / Markdown。

    返回 list[dict]：
        {
            "source": "demo_lab/booking.md",
            "text": "整篇原文..."
        }

    source 使用相对于 input_dir 的 POSIX 风格路径。
    空白文件和符号链接文件跳过。
    """

    input_dir = Path(input_dir)

    if not input_dir.exists():
        raise FileNotFoundError(
            f"目录不存在: {input_dir}"
        )

    if not input_dir.is_dir():
        raise NotADirectoryError(
            f"不是目录: {input_dir}"
        )

    documents = []

    for path in input_dir.rglob("*"):
        if path.is_symlink():
            continue

        if not path.is_file():
            continue

        if (
            path.suffix.lower()
            not in {".txt", ".md"}
        ):
            continue

        text = path.read_text(
            encoding="utf-8-sig"
        )

        if not text.strip():
            continue

        source = (
            path.relative_to(input_dir)
            .as_posix()
        )

        documents.append(
            {
                "source": source,
                "text": text,
            }
        )

    def get_source(document):
        return document["source"]

    documents.sort(
        key=get_source
    )

    return documents


def chunk_document(
    document,
    chunk_size=300,
    chunk_overlap=60,
):
    """按固定字符窗口切块，并保留来源与字符位置。

    start_char 包含，end_char 不包含，且始终满足：
        chunk["text"]
        == document["text"][start_char:end_char]
    """

    if chunk_size <= 0:
        raise ValueError(
            "chunk_size 必须大于 0。"
        )

    if (
        chunk_overlap < 0
        or chunk_overlap >= chunk_size
    ):
        raise ValueError(
            "chunk_overlap 必须满足 "
            "0 <= chunk_overlap < chunk_size。"
        )

    text = document["text"]

    if not text.strip():
        return []

    chunks = []
    document_length = len(text)
    step = chunk_size - chunk_overlap
    start = 0
    chunk_index = 0

    while start < document_length:
        end = min(
            start + chunk_size,
            document_length,
        )

        chunk_text = text[start:end]

        chunks.append(
            {
                "chunk_id": (
                    f"{document['source']}"
                    f"::{chunk_index}"
                ),
                "source": (
                    document["source"]
                ),
                "chunk_index": chunk_index,
                "start_char": start,
                "end_char": end,
                "text": chunk_text,
            }
        )

        if end == document_length:
            break

        chunk_index += 1
        start += step

    return chunks


def save_chunks(
    chunks,
    output_path,
):
    """把 list[dict] 保存为 UTF-8 JSONL。"""

    output_path = Path(
        output_path
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        output_path,
        "w",
        encoding="utf-8",
    ) as f:
        for chunk in chunks:
            line = json.dumps(
                chunk,
                ensure_ascii=False,
            )

            f.write(
                line + "\n"
            )
