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

    # TODO 2：
    # for batch in dataloader:
    #     调用你已经写好的 train_one_step(...)
    #     拿到当前 batch 的 loss_value
    #     加到 total_loss

    # TODO 3：
    # 一个 epoch 结束后：
    # average_loss = total_loss / len(dataloader)

    # TODO 4：
    # return average_loss

    raise NotImplementedError(
        "TODO：完成一个 epoch 的训练循环。"
    )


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

    # TODO 6：
    # for epoch in range(epochs):
    #     调用 train_one_epoch(...)
    #     得到 average_loss
    #     加入 history
    #     打印当前 epoch 和 average_loss

    # TODO 7：
    # return history

    raise NotImplementedError(
        "TODO：完成多 Epoch Training Loop。"
    )
