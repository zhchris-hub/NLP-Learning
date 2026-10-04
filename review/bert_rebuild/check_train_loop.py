"""BERT 重建 · 第四关检查入口。

验证：
1. train_one_epoch() 能遍历完整 DataLoader；
2. train() 能连续训练多个 epoch；
3. 每个 epoch 都返回一个有限的平均 loss；
4. 训练后分类头参数发生变化。

注意：
这里只验证训练链路，不要求 toy 数据上的 loss 必须单调下降。
"""

import math

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from dataset import TextClassificationDataset
from model import BertClassifier
from train_loop import train


MODEL_NAME = "google-bert/bert-base-chinese"
MAX_LENGTH = 32
BATCH_SIZE = 2
NUM_LABELS = 2
EPOCHS = 2


def main():
    torch.manual_seed(42)

    examples = [
        {"text": "这家店的服务非常好以后还会再来", "label": 1},
        {"text": "电影节奏紧凑演员表现也很自然", "label": 1},
        {"text": "服务态度很差等了很久也没人处理", "label": 0},
        {"text": "电影剧情混乱看完完全不知道在讲什么", "label": 0},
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
        shuffle=True,
    )

    model = BertClassifier(
        MODEL_NAME,
        num_labels=NUM_LABELS,
        dropout=0.1,
        pooling="cls",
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

    before = (
        model.classifier.weight
        .detach()
        .clone()
    )

    history = train(
        model,
        dataloader,
        optimizer,
        criterion,
        device,
        epochs=EPOCHS,
    )

    after = (
        model.classifier.weight
        .detach()
        .clone()
    )

    print("\nHistory:", history)

    assert isinstance(history, list), (
        f"train() 应返回 list，实际是 {type(history)}"
    )

    assert len(history) == EPOCHS, (
        f"history 长度应为 {EPOCHS}，实际是 {len(history)}"
    )

    for index, value in enumerate(history):
        assert isinstance(value, float), (
            f"第 {index + 1} 个 epoch loss 应为 float。"
        )
        assert math.isfinite(value), (
            f"第 {index + 1} 个 epoch loss 不是有限值：{value}"
        )

    assert not torch.equal(before, after), (
        "训练多个 epoch 后分类头权重仍未变化。"
    )

    print(
        "\nPASS：单步训练已经成功扩展为 "
        "完整 Epoch / 多 Epoch Training Loop。"
    )

    print(
        "下一步：重建 Evaluation，加入 "
        "model.eval() / no_grad() / argmax / metrics。"
    )


if __name__ == "__main__":
    main()
