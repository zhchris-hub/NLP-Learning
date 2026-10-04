"""BERT 重建 · 第五关：自己实现 Evaluation。

评估阶段只做：
    model.eval()
    -> torch.no_grad()
    -> Forward
    -> logits [B, 2]
    -> argmax
    -> predictions [B]
    -> 汇总整个验证集
    -> Accuracy / Precision / Recall / F1

不会 backward，也不会 optimizer.step()。
"""

import token
import torch
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)
from torch._refs import zero_


def evaluate(
    model,
    dataloader,
    device,
):
    """在完整验证集上计算二分类指标。

    返回：
        {
            "accuracy": float,
            "precision": float,
            "recall": float,
            "f1": float,
        }
    """

    # TODO 1：
    # 切换到评估模式。
    # 这会让 Dropout 等模块使用推理行为。
    model.eval()

    # TODO 2：
    # 创建两个空列表：
    # all_predictions
    # all_labels
    #
    # DataLoader 每次只返回一个 batch，
    # 我们需要把整个验证集的预测和标签都收集起来。
    all_predictions = []
    all_labels = []
    # TODO 3：
    # 使用：
    #
    # with torch.no_grad():
    #     for batch in dataloader:
    #
    # 验证阶段不需要构建反向传播计算图。

    with torch.no_grad():
        for batch in dataloader:

            all_labels.extend(batch["labels"].cpu().tolist())
    # TODO 4：
    # 每个 batch 中：
    # 1. 取 input_ids / attention_mask / token_type_ids / labels
    # 2. 搬到 device
    # 3. 调用 model(...) 得到 logits [B, 2]
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            token_type_ids = batch["token_type_ids"].to(device)

            logits = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids
            )
    # TODO 5：
    # 在类别维上做 argmax：
    #
    # logits [B, 2]
    #     ↓
    # predictions [B]
    #
    # 提示：dim=-1。
            predictions = logits.argmax(dim=-1)
    # TODO 6：
    # 把当前 batch 的 predictions 和 labels：
    # 1. 移回 CPU
    # 2. 转成 Python list
    # 3. 用 extend() 加到总列表
    #
    # 注意：
    # append([0, 1]) 会把整个列表作为一个元素加入；
    # extend([0, 1]) 会把 0、1 分别加入。
            all_predictions.extend(predictions.cpu().tolist())
    # TODO 7：
    # 用 sklearn.metrics 计算：
    # accuracy
    # precision
    # recall
    # f1
    #
    # 对 precision / recall / f1 使用 zero_division=0。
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


    # TODO 8：
    # 返回一个 dict，四个 key：
    # accuracy / precision / recall / f1

    return {
        "accuracy":accuracy,
        "precision":precision,
        "recall":recall,
        "f1":f1
    }
