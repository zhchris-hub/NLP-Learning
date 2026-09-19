"""Project 01 entry point.

这个文件是整个 BERT 文本分类项目的“总指挥”：
1. 加载 tokenizer 与数据；
2. 创建 Dataset / DataLoader；
3. 创建 BertClassifier；
4. 完成训练循环；
5. 每个 epoch 结束后在验证集上评估。
"""

from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from evaluate import evaluate
from dataset import TextClassificationDataset, load_examples
from model import BertClassifier


MODEL_NAME = "google-bert/bert-base-chinese"

# 使用当前文件所在目录作为基准，避免从不同工作目录运行时找不到数据。
BASE_DIR = Path(__file__).resolve().parent
TRAIN_PATH = BASE_DIR / "data" / "train.csv"
VALID_PATH = BASE_DIR / "data" / "valid.csv"


def main():
    # ------------------------------------------------------------------
    # 1. Tokenizer + Dataset
    # ------------------------------------------------------------------
    # from_pretrained() 是“加载已有 tokenizer”，不是重新训练 tokenizer。
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    # CSV -> list[dict] -> Dataset。
    train_examples = load_examples(TRAIN_PATH)
    train_dataset = TextClassificationDataset(
        train_examples,
        tokenizer,
        max_length=64,
    )

    valid_examples = load_examples(VALID_PATH)
    valid_dataset = TextClassificationDataset(
        valid_examples,
        tokenizer,
        max_length=64,
    )

    # ------------------------------------------------------------------
    # 2. DataLoader
    # ------------------------------------------------------------------
    # Dataset.__getitem__ 返回单条 [T]；
    # DataLoader 会自动堆叠成 batch [B, T]。
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=4,
        shuffle=True,
    )

    # 验证集不需要打乱顺序。
    valid_dataloader = DataLoader(
        valid_dataset,
        batch_size=4,
        shuffle=False,
    )

    # ------------------------------------------------------------------
    # 3. Model
    # ------------------------------------------------------------------
    # pooling 可选：
    #   "cls"  -> 使用 [CLS] 的最后层表示；
    #   "mean" -> 对 attention_mask=1 的有效 token 做 masked mean pooling。
    #
    # freeze_bert:
    #   False -> Full Fine-tuning，BERT + classifier 一起训练；
    #   True  -> 冻结 BERT，只训练最后的分类器。
    model = BertClassifier(
        MODEL_NAME,
        num_labels=2,
        pooling="mean",
        freeze_bert=False,
    )

    # ------------------------------------------------------------------
    # 4. Device / Loss / Optimizer
    # ------------------------------------------------------------------
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    model.to(device)

    # CrossEntropyLoss 直接接收 logits，不需要提前手动 Softmax。
    criterion = torch.nn.CrossEntropyLoss()

    # 统计“真正参与训练的参数量 / 模型总参数量”。
    # Freeze BERT 时，这一行可以帮助我们确认冻结是否成功。
    trainable_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )
    all_params = sum(
        p.numel()
        for p in model.parameters()
    )

    print(
        f"Trainable params: "
        f"{trainable_params:,} / {all_params:,}"
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=2e-5,
    )

    # ------------------------------------------------------------------
    # 5. Training Loop
    # ------------------------------------------------------------------
    num_epochs = 3

    for epoch in range(num_epochs):
        # train() 切换训练模式，例如开启 Dropout。
        model.train()
        total_loss = 0.0

        for batch in train_dataloader:
            # 模型和参与计算的数据需要位于同一 device。
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            token_type_ids = batch["token_type_ids"].to(device)
            labels = batch["labels"].to(device)

            # 一次标准训练 step：
            # zero_grad -> forward -> loss -> backward -> optimizer.step
            optimizer.zero_grad()

            logits = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
            )

            loss = criterion(
                logits,
                labels,
            )

            # backward() 负责计算梯度；
            # 真正修改参数的是 optimizer.step()。
            loss.backward()
            optimizer.step()

            # loss.item() 把当前标量 loss 取成普通 Python 数值，便于统计。
            total_loss += loss.item()

        average_loss = total_loss / len(train_dataloader)

        print(
            f"Epoch {epoch + 1}/{num_epochs}, "
            f"Loss: {average_loss:.4f}"
        )

        # ------------------------------------------------------------------
        # 6. Validation
        # ------------------------------------------------------------------
        # evaluate() 内部会调用 model.eval() + torch.no_grad()。
        # 验证阶段只做 forward / prediction / metrics，不更新参数。
        metrics = evaluate(
            model,
            valid_dataloader,
            device,
        )

        print(
            f"Valid - "
            f"Accuracy: {metrics['accuracy']:.4f}, "
            f"Precision: {metrics['precision']:.4f}, "
            f"Recall: {metrics['recall']:.4f}, "
            f"F1: {metrics['f1']:.4f}"
        )

    print(f"Loaded {len(train_examples)} training examples.")


if __name__ == "__main__":
    main()
