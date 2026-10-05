"""第一阶段已写好的入口：生成 chunks.jsonl；此时还没有向量索引。"""

from config import CHUNKS_PATH, CHUNK_OVERLAP, CHUNK_SIZE, RAW_DIR
from ingest import chunk_document, load_documents, save_chunks


def main(
    input_dir=RAW_DIR,
    output_path=CHUNKS_PATH,
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
):
    """串联三个核心函数，不替你实现读取、切块和序列化算法。"""
    documents = load_documents(input_dir)
    if not documents:
        raise ValueError("未找到非空 TXT / Markdown 文档，请检查输入目录。")

    all_chunks = []
    for document in documents:
        chunks = chunk_document(document, chunk_size, chunk_overlap)
        all_chunks.extend(chunks)

    if not all_chunks:
        raise ValueError("没有生成片段，请检查 chunk_document。")
    save_chunks(all_chunks, output_path)

    print("读取文档数:", len(documents))
    print("生成片段数:", len(all_chunks))
    print("片段文件:", output_path)
    first = all_chunks[0]
    print("首块来源:", first["source"])
    print("首块编号:", first["chunk_id"])
    print("首块字符范围:", first["start_char"], first["end_char"])
    print("首块预览:", repr(first["text"][:100]))
    print("本阶段只生成文本片段；Embedding / 向量索引在下一阶段接入。")
    return all_chunks


if __name__ == "__main__":
    main()
