"""Capstone 配置：路径、切块参数与模型名称。"""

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

EVAL_CASES_PATH = (
    BASE_DIR
    / "data"
    / "eval_cases.jsonl"
)

ENCODER_MODEL_NAME = (
    "sentence-transformers/"
    "paraphrase-multilingual-MiniLM-L12-v2"
)

RERANKER_MODEL_NAME = (
    "cross-encoder/"
    "mmarco-mMiniLMv2-L12-H384-v1"
)

GENERATOR_MODEL_NAME = (
    "Qwen/"
    "Qwen2.5-1.5B-Instruct"
)

# 这里按 Python 字符串位置计数，不是 tokenizer 的 token 数。
CHUNK_SIZE = 300
CHUNK_OVERLAP = 60

DEFAULT_RETRIEVE_TOP_K = 5
DEFAULT_FINAL_TOP_K = 3
