"""Project 01: evaluation helpers.

评估阶段只做：
forward -> prediction -> metrics

不会 backward，也不会 optimizer.step()。
"""

import torch
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


def evaluate(model, dataloader, device):
    """在完整验证集上计算 accuracy / precision / recall / f1。"""

    # eval() 切换模型行为，例如关闭 Dropout。
    model.eval()

    # DataLoader 每次只给一个 batch；
    # 这里把所有 batch 的 prediction / label 收集起来，
    # 最后对整个验证集统一计算指标。
    all_predictions = []
    all_labels = []

    # 验证阶段不需要梯度，也不需要构建反向传播计算图。
    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            token_type_ids = batch["token_type_ids"].to(device)
            labels = batch["labels"].to(device)

            # logits shape: [B, num_labels]
            logits = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
            )

            # 在最后一个“类别维”上选择分数最大的类别：
            # [B, num_labels] -> [B]
            predictions = logits.argmax(dim=-1)

            # sklearn 接收普通 CPU 数据。
            # extend() 把每个 batch 的结果追加进同一个一维列表。
            all_predictions.extend(predictions.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

    accuracy = accuracy_score(
        all_labels,
        all_predictions,
    )

    # zero_division=0：
    # 如果模型没有预测任何正类等极端情况导致分母为 0，
    # 指标返回 0，而不是产生未定义值警告。
    precision = precision_score(
        all_labels,
        all_predictions,
        zero_division=0,
    )

    recall = recall_score(
        all_labels,
        all_predictions,
        zero_division=0,
    )

    f1 = f1_score(
        all_labels,
        all_predictions,
        zero_division=0,
    )

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }
