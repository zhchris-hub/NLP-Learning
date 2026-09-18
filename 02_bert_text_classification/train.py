"""Project 01 entry point.

不要一次把所有 TODO 写完。按照 README 的 milestone 顺序推进。
"""

from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from evaluate import evaluate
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

    valid_examples = load_examples(VALID_PATH)
    valid_dataset = TextClassificationDataset(valid_examples, tokenizer, max_length=64)

    # Milestone 1 完成后：先创建 DataLoader，只取一个 batch，打印 key / type / shape。
    # 不要急着训练。
    # TODO 1B
    train_dataloader = DataLoader(
        train_dataset,
        batch_size = 4,
        shuffle = True
    )
    valid_dataloader = DataLoader(
        valid_dataset,
        batch_size = 4,
        shuffle = False
    )

    # Milestone 2 完成后再创建模型并测试单个 batch forward。
    model = BertClassifier(MODEL_NAME, num_labels=2, pooling="mean", freeze_bert=False)

    # model.eval()

    # with torch.no_grad():
    #     logits = model(
    #         input_ids=batch["input_ids"],
    #         attention_mask=batch["attention_mask"],
    #         token_type_ids=batch["token_type_ids"]
    #     )

    # print("logits:", logits)
    # print("logits shape:", logits.shape)

    # Milestone 3：自己补完整 training loop。
    # TODO 3

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model.to(device)
    criterion = torch.nn.CrossEntropyLoss()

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
        lr=2e-5
    )
    
    num_epochs = 3

    for epoch in range(num_epochs):
        model.train()

        total_loss = 0.0

        for batch in train_dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            token_type_ids = batch["token_type_ids"].to(device)
            labels = batch["labels"].to(device)

            optimizer.zero_grad()

            logits = model(
                input_ids = input_ids,
                attention_mask = attention_mask,
                token_type_ids = token_type_ids
            )

            loss = criterion(
                logits,
                labels
            )

            loss.backward()

            optimizer.step()

            total_loss += loss.item()
        average_loss = total_loss/len(train_dataloader)

        print(
            f"Epoch {epoch + 1}/{num_epochs}, "
            f"Loss: {average_loss:.4f}"
        )

        metrics = evaluate(
            model,
            valid_dataloader,
            device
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
