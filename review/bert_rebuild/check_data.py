"""BERT 重建 · 第一关检查入口。

这份检查代码已经写好，先不要修改它以绕过检查。
它只加载 tokenizer，检查 Dataset / DataLoader，不下载 BERT 模型权重。
Dataset 尚未补全时出现 NotImplementedError 是预期结果。
"""

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from dataset import TextClassificationDataset


MODEL_NAME = "google-bert/bert-base-chinese"
MAX_LENGTH = 64
BATCH_SIZE = 4


def check_sequence_fields(data, expected_shape):
    """检查三个 BERT 输入字段：是否存在、是否为 Tensor、shape 和 dtype。"""
    for key in ("input_ids", "attention_mask", "token_type_ids"):
        assert key in data, f"返回结果缺少字段：{key}"
        value = data[key]
        assert isinstance(value, torch.Tensor), f"{key} 应为 Tensor，不是 {type(value)}"
        assert tuple(value.shape) == expected_shape, (
            f"{key} 的 shape 应为 {expected_shape}，实际为 {tuple(value.shape)}"
        )
        assert value.dtype == torch.long, f"{key} 应为 torch.long，实际为 {value.dtype}"


def check_labels(data, expected_shape):
    """检查分类标签：一条样本是标量，一批样本是一维整数 Tensor。"""
    assert "labels" in data, "返回结果缺少 labels；tokenizer 不会自动生成分类标签。"
    labels = data["labels"]
    assert isinstance(labels, torch.Tensor), "labels 应为 Tensor。"
    assert tuple(labels.shape) == expected_shape, (
        f"labels 的 shape 应为 {expected_shape}，实际为 {tuple(labels.shape)}"
    )
    assert labels.dtype == torch.long, "分类 labels 请使用 torch.long。"


def print_fields(title, data):
    """打印字段的类型、形状和元素类型，方便对照数据流。"""
    print(title)
    for key, value in data.items():
        print(key, type(value), value.shape, value.dtype)


def main():
    # 取自原项目 02_bert_text_classification/data/train.csv。
    # 本关先用四条内置样本，不要求重新实现 CSV 读取。
    examples = [
        {"text": "这家店的服务非常好以后还会再来", "label": 1},
        {"text": "电影节奏紧凑演员表现也很自然", "label": 1},
        {"text": "服务态度很差等了很久也没人处理", "label": 0},
        {"text": "电影剧情混乱看完完全不知道在讲什么", "label": 0},
    ]

    print("本关只检查 Dataset / DataLoader，不加载 BERT 模型权重。")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    dataset = TextClassificationDataset(
        examples,
        tokenizer,
        max_length=MAX_LENGTH,
    )

    print("样本数量:", len(dataset))
    assert len(dataset) == len(examples), "__len__ 应返回全部样本的数量。"

    # 先检查所有单条样本，避免只对第 0 条实现正确。
    for index in range(len(dataset)):
        sample = dataset[index]
        check_sequence_fields(sample, (MAX_LENGTH,))
        check_labels(sample, ())
        assert sample["labels"].item() == examples[index]["label"], (
            f"第 {index} 条样本的标签与原始数据不一致。"
        )
        if index == 0:
            print_fields("\n单条样本:", sample)

    # 不打乱，便于核对标签顺序；以后正式训练时再讨论 shuffle=True。
    dataloader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )
    batch = next(iter(dataloader))

    check_sequence_fields(batch, (BATCH_SIZE, MAX_LENGTH))
    check_labels(batch, (BATCH_SIZE,))
    print_fields("\n一个 batch:", batch)

    expected_labels = torch.tensor([1, 1, 0, 0], dtype=torch.long)
    assert torch.equal(batch["labels"], expected_labels), "batch 标签顺序应为 [1, 1, 0, 0]。"
    print("\nbatch labels:", batch["labels"])
    print("\nPASS：本关的数量、字段、shape、dtype 与标签检查通过。")
    print("下一步：提交你实现的 dataset.py 和这次输出，再重建 BertClassifier。")


if __name__ == "__main__":
    main()
