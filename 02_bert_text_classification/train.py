"""Project 01 entry point.

不要一次把所有 TODO 写完。按照 README 的 milestone 顺序推进。
"""

from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from dataset import TextClassificationDataset, load_examples
from model import BertClassifier


MODEL_NAME = "google-bert/bert-base-chinese"
BASE_DIR = Path(__file__).resolve().parent
TRAIN_PATH = BASE_DIR / "data" / "train.csv"
VALID_PATH = BASE_DIR / "data" / "valid.csv"


def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    train_examples = load_examples(TRAIN_PATH)
    train_dataset = TextClassificationDataset(train_examples, tokenizer, max_length=64)

    # Milestone 1 完成后：先创建 DataLoader，只取一个 batch，打印 key / type / shape。
    # 不要急着训练。
    # TODO 1B
    train_dataloader = DataLoader(
        train_dataset,
        batch_size = 4,
        shuffle = True
    )

    batch = next(iter(train_dataloader))

    print("batch keys: ",batch.keys())
    for key,value in batch.items():
        print(key, type(value), value.shape)
    # Milestone 2 完成后再创建模型并测试单个 batch forward。
    # model = BertClassifier(MODEL_NAME, num_labels=2)

    # Milestone 3：自己补完整 training loop。
    # TODO 3

    print(f"Loaded {len(train_examples)} training examples.")
    print("Current target: finish Dataset TODO first.")


if __name__ == "__main__":
    main()
