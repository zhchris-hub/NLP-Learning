"""BERT 重建 · 第三关检查入口。

检查一个 batch 是否真正完成：
Forward -> Loss -> Backward -> Optimizer Step。

这不是完整训练脚本，只做一次参数更新。
"""

import math

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from dataset import TextClassificationDataset
from model import BertClassifier
from train_step import train_one_step


MODEL_NAME = "google-bert/bert-base-chinese"
MAX_LENGTH = 32
BATCH_SIZE = 2
NUM_LABELS = 2


def main():
    torch.manual_seed(42)

    examples = [
        {"text": "这家店的服务非常好以后还会再来", "label": 1},
        {"text": "服务态度很差等了很久也没人处理", "label": 0},
    ]

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME
    )

    dataset = TextClassificationDataset(
        examples,
        tokenizer,
        max_length=MAX_LENGTH,
    )

    dataloader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    batch = next(iter(dataloader))

    model = BertClassifier(
        MODEL_NAME,
        num_labels=NUM_LABELS,
        dropout=0.1,
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    model.to(device)

    criterion = torch.nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=2e-5,
    )

    # 保存更新前的分类头权重。
    # detach().clone() 确保它不会跟着后面的 optimizer.step() 一起变化。
    before = (
        model.classifier.weight
        .detach()
        .clone()
    )

    loss_value = train_one_step(
        model,
        batch,
        optimizer,
        criterion,
        device,
    )

    after = (
        model.classifier.weight
        .detach()
        .clone()
    )

    print("device:", device)
    print("loss:", loss_value)
    print(
        "classifier grad is None:",
        model.classifier.weight.grad is None,
    )
    print(
        "classifier weight changed:",
        not torch.equal(before, after),
    )

    assert isinstance(loss_value, float), (
        f"train_one_step 应返回 Python float，实际是 {type(loss_value)}"
    )

    assert math.isfinite(loss_value), (
        f"loss 应为有限数值，实际是 {loss_value}"
    )

    assert model.classifier.weight.grad is not None, (
        "backward() 后 classifier.weight.grad 不应为 None。"
    )

    assert not torch.equal(before, after), (
        "分类头权重没有变化：请检查 optimizer.step() 是否真正执行。"
    )

    print(
        "\nPASS：一个 batch 已完成 "
        "Forward -> Loss -> Backward -> Optimizer Step。"
    )
    print(
        "下一步：把这个单步训练扩展成完整 Epoch / 多 Epoch Training Loop。"
    )


if __name__ == "__main__":
    main()
