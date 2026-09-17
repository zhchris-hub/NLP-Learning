"""Project 01: dataset layer.

第一阶段只负责：CSV -> Python examples -> tokenizer -> Tensor dict。
"""

import csv
from pathlib import Path

import torch
from torch.utils.data import Dataset


def load_examples(csv_path: str | Path) -> list[dict]:
    """读取 text,label 两列 CSV。这个函数已经实现，先把注意力放在 Dataset。"""
    examples = []
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            examples.append({"text": row["text"], "label": int(row["label"])})
    return examples


class TextClassificationDataset(Dataset):
    def __init__(self, examples, tokenizer, max_length: int = 64):
        self.examples = examples
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        """TODO 1 — 这是你接手后的第一个任务。

        目标：
        1. 取出 self.examples[index]
        2. 用 self.tokenizer 编码 text
        3. 开启 truncation，并固定到 max_length
        4. return_tensors="pt"
        5. 把 tokenizer 产生的 [1, T] 去掉 batch 这一维，变成 [T]
        6. 加入 labels（torch.long）
        7. 返回一个 dict

        不要直接照抄完整答案。先根据 Lesson 15 自己写。
        """
        example = self.examples[index]
        text = example["text"]
        label = example["label"]
        encoding = self.tokenizer(
            text,
            truncation = True,
            padding = "max_length",
            max_length = self.max_length,
            return_tensors = "pt"
        )

        for key,value in encoding.items():
            encoding[key] = value.squeeze(0)

        encoding["labels"] = torch.tensor(
            label,
            dtype = torch.long
        )

        return encoding
