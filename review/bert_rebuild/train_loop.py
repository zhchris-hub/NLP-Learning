"""BERT 重建 · 第四关：从单个 Step 扩展到完整 Training Loop。

你已经完成：
    train_one_step(...)

这一关继续搭两层：

    train_one_epoch(...)
        ↓
    train(...)

目标：
一个 batch
    ↓
一个 epoch
    ↓
多个 epoch

这一关仍然不做 validation / metrics。
"""

from train_step import train_one_step


def train_one_epoch(
    model,
    dataloader,
    optimizer,
    criterion,
    device,
):
    """训练完整一个 epoch，并返回平均 loss。

    输入：
        dataloader：会依次产生多个 batch

    返回：
        average_loss：Python float
    """

    # TODO 1：
    # 初始化 total_loss，用来累计每个 batch 的 loss。
    total_loss = 0.0
    # TODO 2：
    # for batch in dataloader:
    #     调用你已经写好的 train_one_step(...)
    #     拿到当前 batch 的 loss_value
    #     加到 total_loss
    for batch in dataloader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        token_type_ids = batch["token_type_ids"].to(device)
        labels = batch["labels"].to(device)

        model.train()

        optimizer.zero_grad()

        logits = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids
        )

        loss = criterion(
            logits,
            labels
        )

        total_loss += loss.item()

        loss.backward()

        optimizer.step()

    # TODO 3：
    # 一个 epoch 结束后：
    # average_loss = total_loss / len(dataloader)
    average_loss = total_loss / len(dataloader)
    # TODO 4：
    # return average_loss

    return average_loss


def train(
    model,
    dataloader,
    optimizer,
    criterion,
    device,
    epochs=2,
):
    """训练多个 epoch，并返回每个 epoch 的平均 loss。

    返回：
        history: list[float]

    例如：
        [0.81, 0.65, 0.54]
    """

    # TODO 5：
    # 创建空列表 history。
    history = []
    # TODO 6：
    # for epoch in range(epochs):
    #     调用 train_one_epoch(...)
    #     得到 average_loss
    #     加入 history
    #     打印当前 epoch 和 average_loss

    for epoch in range(epochs):
        average_loss = train_one_epoch(
            model,
            dataloader,
            optimizer,
            criterion,
            device
        )

        history.append(average_loss)
    # TODO 7：
    # return history

    return history

