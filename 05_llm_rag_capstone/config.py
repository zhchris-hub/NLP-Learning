"""第一阶段配置；只定义路径与字符切块参数，不加载模型。"""

from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "data" / "raw"
CHUNKS_PATH = BASE_DIR / "data" / "processed" / "chunks.jsonl"

# 这里按 Python 字符串位置计数，不是 tokenizer 的 token 数。
CHUNK_SIZE = 300
CHUNK_OVERLAP = 60
