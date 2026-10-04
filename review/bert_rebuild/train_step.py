"""BERT 重建 · 第三关：自己实现一个完整训练 Step。

这一关只处理一个 batch，不写完整 epoch。

目标链路：
batch
  -> 搬到 device
  -> model.train()
  -> optimizer.zero_grad()
  -> forward
  -> logits [B, 2]
  -> CrossEntropyLoss(logits, labels)
  -> loss.backward()
  -> optimizer.step()
  -> 返回 Python float loss
"""


def train_one_step(
    model,
    batch,
    optimizer,
    criterion,
    device,
):
    """完成一个 batch 的标准监督学习训练步骤。

    batch 中包含：
        input_ids:       Tensor [B, T]
        attention_mask:  Tensor [B, T]
        token_type_ids:  Tensor [B, T]
        labels:          Tensor [B]

    返回：
        loss_value: Python float
    """

    # TODO 1：
    # 切换到训练模式。
    # 提示：这会影响 Dropout 等模块。
    model.train()
    # TODO 2：
    # 从 batch 取出 input_ids / attention_mask /
    # token_type_ids / labels，并全部移动到 device。
    #
    # 目标 shape 不变：
    # [B, T] -> [B, T]
    # [B]    -> [B]

    input_ids = batch["input_ids"].to(device)
    attention_mask = batch["attention_mask"].to(device)
    token_type_ids = batch["token_type_ids"].to(device)
    labels = batch["labels"].to(device)

    # TODO 3：
    # 清空上一次训练 step 留下的梯度。
    optimizer.zero_grad()

    # TODO 4：
    # 调用 model(...) 做 Forward，得到 logits [B, 2]。
    logits = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        token_type_ids=token_type_ids
    )

    # TODO 5：
    # 用 criterion(logits, labels) 计算标量 loss。
    #
    # CrossEntropyLoss 这里吃：
    # logits: [B, num_labels]
    # labels: [B]，每个元素是类别编号 0 / 1。

    loss = criterion(
        logits,
        labels
    )
    # TODO 6：
    # 反向传播，计算所有 requires_grad=True 参数的梯度。
    loss.backward()

    # TODO 7：
    # optimizer 根据梯度真正更新参数。
    optimizer.step()
    # TODO 8：
    # 返回 loss.item()，把标量 Tensor 变成 Python float。

    return loss.item()

    