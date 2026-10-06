"""Capstone 第一阶段：读取文档 -> 带来源的字符切块 -> 保存 JSONL。

三个核心函数由你实现；build_kb.py 负责把它们串起来。
本阶段只处理受信任的本地 UTF-8 TXT / Markdown，不解析 PDF、不调用模型。
"""

import json
from pathlib import Path

# 讲文件夹下文档保存下来，用于后续处理
def load_documents(input_dir):
    """递归读取目录，返回 list[dict]，一项是一整篇文档。

    输入：str 或 Path，必须是存在的目录。
    返回示例：
        {"source": "demo_lab/booking.md", "text": "整篇原文..."}

    约定：
    - 只接收 .txt / .md，后缀不区分大小写；忽略其他文件。
    - source 是相对于 input_dir 的路径，用 / 分隔，不用机器绝对路径。
    - 按 source 字符串升序返回，不能依赖文件系统遍历顺序。
    - 用 utf-8-sig 读取：兼容有 BOM 的 UTF-8 文件。
    - 空文件或全文只有空白时跳过；其他文档保留全部首尾空白。
    - 目录不存在抛 FileNotFoundError；输入是文件抛 NotADirectoryError。
    - 解码错误不要悄悄吞掉；本阶段不处理目录中的符号链接文件。

    可查询的 API：Path、exists、is_dir、rglob、is_file、is_symlink、
    suffix.lower()、read_text、relative_to、as_posix、sorted / list.sort。
    """
    # TODO：检查目录 -> 找文本文件 -> 读取 -> 过滤空白全文 -> 按来源排序。
    documents = []

    input_dir = Path(input_dir)

    if not input_dir.exists():
        raise FileNotFoundError(
            f"目录不存在: {input_dir}"
        )

    if not input_dir.is_dir():
        raise NotADirectoryError(
            f"不是目录: {input_dir}"
        )

    for path in input_dir.rglob("*"):
        if path.is_file():

            if path.suffix.lower() in {".txt",".md"}:

                source = path.relative_to(input_dir).as_posix()

                text = path.read_text(encoding="utf-8-sig")
                if not text.strip():
                    continue

                document = {
                    "source":source,
                    "text":text,
                }

                documents.append(document)

    def get_source(document):
        return document["source"]

    documents.sort(
        key=get_source
    )

    return documents

# 将每一份文档进行chunk切片成为一个列表
def chunk_document(document, chunk_size=300, chunk_overlap=60):
    """把一整篇文档切成有重叠的片段，返回 list[dict]。

    输入 document 与 load_documents 的一项一致，不要修改原字典。
    输出每项必须具有：
        chunk_id:    str，例如 "demo_lab/booking.md::0"
        source:      str，原文档的 source
        chunk_index: int，在该文档内部从 0 连续编号
        start_char:  int，开始位置（包含）
        end_char:    int，结束位置（不包含）
        text:        str，必须严格等于原文 text[start_char:end_char]

    算法约定（本项目第一版，不是所有 RAG 的统一标准）：
    - chunk_size > 0，0 <= chunk_overlap < chunk_size，否则 ValueError。
    - 参数先验证；空白全文返回 []。
    - 从 start=0 开始；每次最多取 chunk_size 个字符。
    - 下次向前推进 chunk_size - chunk_overlap 个字符。
    - 某块到达文末立即结束，不再生成只有重复尾部的新块。
    - 不对片段使用 strip；否则 text 和字符位置对不上。
    - 不足一块的文档保留一块；最后一块允许短一些。
    - chunk_id 使用 source + "::" + str(chunk_index)。

    例：ABCDEFGHIJKL，size=5，overlap=2：
        [0:5] ABCDE， [3:8] DEFGH， [6:11] GHIJK， [9:12] JKL。
    """
    # TODO：验证参数 -> 循环取切片 -> 加上来源/编号/位置 -> 返回片段列表。
    if chunk_size <= 0:
        raise ValueError(
            "chunk_size为零"
        )
    
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError(
            "chunk_overlap值小于0或者大于整个chunk_size"
        )

    chunks = []

    text = document["text"]

    if not text.strip():
        return []

    document_length = len(document["text"])

    start = 0
    chunk_index = 0
    step = chunk_size - chunk_overlap

    
    while start < document_length:
        end = min(
            start + chunk_size,
            document_length,
        )

        chunk_text = text[start:end]

        chunk = {
            "chunk_id": f"{document['source']}::{chunk_index}",
            "source":document["source"],
            "chunk_index":chunk_index,
            "start_char":start,
            "end_char":end,
            "text":text[start:end],
        }

        chunks.append(chunk)

        if end == document_length:
            break

        chunk_index += 1
        start += step

    return chunks

# 保存最终的chunks以jsonl的形式保存在文件中
def save_chunks(chunks, output_path):
    """把 list[dict] 保存为 UTF-8 JSONL，返回 None。

    自动创建父目录；每行一个 JSON 对象，中文保持可读。
    每次覆盖本项目的生成文件，不追加旧数据；空列表写成空文件。
    不要把整个列表写成一个 JSON 数组，不要修改传入的 chunks。

    可查询的 API：Path.parent.mkdir(parents=True, exist_ok=True)、
    open(..., "w", encoding="utf-8")、json.dumps(..., ensure_ascii=False)。
    """
    # TODO：准备输出目录 -> 逐条序列化 -> 每条后面加换行 -> 写文件。
    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(output_path, "w", encoding="utf-8") as f:

        for chunk in chunks:

            line = json.dumps(
                chunk,
                ensure_ascii=False,
            )

            f.write(line + "\n")
