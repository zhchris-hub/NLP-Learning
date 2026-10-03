"""BERT 重建 · 第一关：自己实现 Dataset。

只补全下面三个方法；本文件不加载 BERT 模型，不训练。
输入是 list[dict]，每条样本包含 text: str、label: int。
返回单条样本时，序列字段为 Tensor [T]，labels 为标量 Tensor []。
"""

from doctest import Example
from math import e
import torch
from torch.utils.data import Dataset


class TextClassificationDataset(Dataset):
    """把原始文本及分类标签转换为模型能够使用的单条 Tensor 样本。"""

    def __init__(self, examples, tokenizer, max_length=64):
        """TODO 1：保存 examples、tokenizer、max_length，供其他方法使用。

        examples: list[dict]，例如 [{"text": "体验很好", "label": 1}]。
        tokenizer: 已经创建好的 BERT tokenizer，不需要在这里重新加载。
        max_length: 编码后每条序列统一使用的 token 位置数。
        """
        super.init()
        self.examples = examples
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        """TODO 2：返回样本总数，类型为 int。"""
        return len(self.examples)

    def __getitem__(self, index):
        """TODO 3：取出并编码第 index 条样本，返回字典式结构。

        目标接口（T = max_length）：
            input_ids:      torch.long Tensor [T]
            attention_mask: torch.long Tensor [T]
            token_type_ids: torch.long Tensor [T]（本关使用 BERT tokenizer）
            labels:         torch.long Tensor []，数值为该句的类别 0 或 1

        处理顺序提示：
            取原始样本 -> 提取 text / label -> tokenizer -> 整理形状
            -> 加入分类标签 -> 返回。

        要求：不足 max_length 时补齐，超过时截断。
        单条 tokenizer 输出有 batch 维 [1, T]；Dataset 返回的是 [T]。
        这里是一句一个分类标签，不是 SFT 的逐 token labels / -100 mask。
        """
        example = self.examples[index]
        text = example["text"]
        label = example["label"]

        encoding = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensor="pt"
        )

        for key, value in encoding.items():
            encoding[key] = value.squeeze(0)
        
        encoding["labels"] = torch.tensor(
            label,
            dtype=torch.long
        )

        return encoding