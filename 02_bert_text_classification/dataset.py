"""Project 01: dataset layer.

这一层负责把 CSV 中的原始文本样本转换成模型训练需要的 Tensor 字典：
CSV -> Python examples -> tokenizer -> Tensor dict。
"""

import csv
from pathlib import Path

import torch
from torch.utils.data import Dataset


def load_examples(csv_path: str | Path) -> list[dict]:
    """读取包含 text,label 两列的 CSV，并转换成 Python 样本列表。"""
    examples = []

    # DictReader 会利用 CSV 第一行表头，把每一行读取成一个 dict。
    # 例如：{"text": "这家店很好", "label": "1"}
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            # CSV 中读出的 label 默认是字符串，因此转成 int。
            examples.append({"text": row["text"], "label": int(row["label"])})

    return examples


class TextClassificationDataset(Dataset):
    """把原始 text/label 样本包装成 PyTorch Dataset。"""

    def __init__(self, examples, tokenizer, max_length: int = 64):
        # examples: load_examples() 返回的 list[dict]
        # tokenizer: Hugging Face tokenizer 对象
        # max_length: 每条序列统一到的最大 Token 长度
        self.examples = examples
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        """返回数据集中一共有多少条样本。"""
        return len(self.examples)

    def __getitem__(self, index):
        """根据 index 返回一条已经编码好的训练样本。

        返回格式大致为：
        {
            "input_ids": Tensor[T],
            "token_type_ids": Tensor[T],   # BERT tokenizer 通常会提供
            "attention_mask": Tensor[T],
            "labels": Tensor(scalar),
        }

        DataLoader 之后会把多条 [T] 自动堆叠成 [B, T]。
        """
        # 1. 从原始 Python 样本列表中取出第 index 条样本。
        # example 是 dict，例如：{"text": "这家店很好", "label": 1}
        example = self.examples[index]
        text = example["text"]
        label = example["label"]

        # 2. 把原始字符串转换成 BERT 可以接收的模型输入。
        # truncation=True：超过 max_length 时截断。
        # padding="max_length"：不足 max_length 时使用 [PAD] 补齐。
        # return_tensors="pt"：直接返回 PyTorch Tensor。
        # 此时每个 Tensor 的 shape 是 [1, T]，因为 tokenizer
        # 即使只处理一句话，也会保留一个大小为 1 的 batch 维。
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )

        # 3. Dataset 的 __getitem__ 只负责返回“一条样本”。
        # 因此把 tokenizer 产生的 [1, T] 去掉第 0 维，变成 [T]。
        # 之后 DataLoader 会重新把多条 [T] 叠成真正的 [B, T]。
        for key, value in encoding.items():
            encoding[key] = value.squeeze(0)

        # 4. tokenizer 只知道文本，不知道监督学习中的正确标签。
        # 因此我们自己把 label 加进返回字典。
        # CrossEntropyLoss 需要类别编号使用整数 LongTensor。
        encoding["labels"] = torch.tensor(
            label,
            dtype=torch.long,
        )

        # 5. 返回一条完整训练样本，后续由 DataLoader 组成 batch。
        return encoding
