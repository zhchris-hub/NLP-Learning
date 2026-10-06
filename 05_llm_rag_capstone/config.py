"""Capstone 配置：路径、切块参数与当前 Embedding 模型。"""

from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent

RAW_DIR = (
    BASE_DIR
    / "data"
    / "raw"
)

CHUNKS_PATH = (
    BASE_DIR
    / "data"
    / "processed"
    / "chunks.jsonl"
)

EMBEDDINGS_PATH = (
    BASE_DIR
    / "artifacts"
    / "embeddings.npy"
)

ENCODER_MODEL_NAME = (
    "sentence-transformers/"
    "paraphrase-multilingual-MiniLM-L12-v2"
)

# 这里按 Python 字符串位置计数，不是 tokenizer 的 token 数。
CHUNK_SIZE = 300
CHUNK_OVERLAP = 60
