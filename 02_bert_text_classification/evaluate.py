"""Project 01: evaluation helpers.

训练循环跑通后再完成这里。
"""


import torch
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


def evaluate(model, dataloader, device):
    """TODO 4 — 返回至少 accuracy / precision / recall / f1。

    提示：
    - model.eval()
    - torch.no_grad()
    - logits.argmax(dim=-1)
    - 收集 prediction / label
    - 使用 sklearn.metrics
    """
    model.eval()

    all_predictions = []
    all_labels = []

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            token_type_ids = batch["token_type_ids"].to(device)
            labels = batch["labels"].to(device)

            logits = model(
                input_ids = input_ids,
                attention_mask = attention_mask,
                token_type_ids = token_type_ids
            )

            predictions = logits.argmax(dim=-1)

            all_predictions.extend(predictions.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

    accuracy = accuracy_score(
        all_labels,
        all_predictions
    )

    precision = precision_score(
        all_labels,
        all_predictions,
        zero_division=0
    )

    recall = recall_score(
        all_labels,
        all_predictions,
        zero_division=0
    )

    f1 = f1_score(
        all_labels,
        all_predictions,
        zero_division=0
    )

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1
    }
