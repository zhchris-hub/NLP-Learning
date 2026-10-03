"""BERT 重建 · 第二关检查入口。

这份脚本负责：
1. 复用你第一关完成的 Dataset；
2. DataLoader 组成 batch；
3. 加载你自己实现的 BertClassifier；
4. 跑一次 Forward；
5. 检查 logits 是否为 [B, 2]。

暂时不计算 Loss，不训练。
"""

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from dataset import TextClassificationDataset
from model import BertClassifier


MODEL_NAME = "google-bert/bert-base-chinese"
MAX_LENGTH = 64
BATCH_SIZE = 4
NUM_LABELS = 2


def main():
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
        shuffle=False,
    )

    batch = next(iter(dataloader))

    print("输入 batch：")
    print("input_ids:", batch["input_ids"].shape)
    print("attention_mask:", batch["attention_mask"].shape)
    print("token_type_ids:", batch["token_type_ids"].shape)
    print("labels:", batch["labels"].shape)

    model = BertClassifier(
        MODEL_NAME,
        num_labels=NUM_LABELS,
        dropout=0.1,
    )

    model.eval()

    with torch.no_grad():
        logits = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            token_type_ids=batch["token_type_ids"],
        )

    print("\n模型输出：")
    print("logits type:", type(logits))
    print("logits shape:", logits.shape)
    print("logits dtype:", logits.dtype)
    print("logits:")
    print(logits)

    assert isinstance(logits, torch.Tensor), (
        f"forward() 应返回 Tensor logits，实际得到 {type(logits)}"
    )

    assert tuple(logits.shape) == (BATCH_SIZE, NUM_LABELS), (
        "logits shape 应为 "
        f"{(BATCH_SIZE, NUM_LABELS)}，"
        f"实际为 {tuple(logits.shape)}"
    )

    assert torch.is_floating_point(logits), (
        "logits 应是浮点 Tensor。"
    )

    print(
        "\nPASS：Dataset -> DataLoader -> "
        "BERT -> CLS Pooling -> Linear 的 Forward 已跑通。"
    )

    print(
        "下一步：在当前模型基础上补 Masked Mean Pooling，"
        "再进入 Loss / Backward / Optimizer。"
    )


if __name__ == "__main__":
    main()
