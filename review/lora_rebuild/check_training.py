"""LoRA 重建 · 第二块快速检查。

不下载 Qwen。
使用 ToyTokenizer + ToyModel 验证：
- Prompt labels 是否正确 mask 为 -100
- optimizer 是否只接收可训练参数
- Forward / Loss / Backward / Step
- 多样本、多 Epoch history
"""

from types import SimpleNamespace

import torch
from torch import nn

from train_lora import (
    build_optimizer,
    prepare_training_sample,
    train,
    train_one_step,
)


class ToyTokenizer:
    def apply_chat_template(
        self,
        messages,
        tokenize=False,
        add_generation_prompt=False,
    ):
        assert tokenize is False

        if len(messages) == 3:
            assert add_generation_prompt is False
            return "FULL"

        if len(messages) == 2:
            assert add_generation_prompt is True
            return "PROMPT"

        raise AssertionError(
            f"unexpected messages length: {len(messages)}"
        )

    def __call__(
        self,
        text,
        return_tensors=None,
        add_special_tokens=None,
    ):
        assert return_tensors == "pt"
        assert add_special_tokens is False

        if text == "FULL":
            input_ids = torch.tensor(
                [[10, 11, 12, 13, 14]],
                dtype=torch.long,
            )
        elif text == "PROMPT":
            input_ids = torch.tensor(
                [[10, 11, 12]],
                dtype=torch.long,
            )
        else:
            raise AssertionError(
                f"unexpected text: {text}"
            )

        attention_mask = torch.ones_like(
            input_ids
        )

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }


class ToyModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.frozen = nn.Parameter(
            torch.tensor(2.0),
            requires_grad=False,
        )

        self.adapter_weight = nn.Parameter(
            torch.tensor(0.0),
            requires_grad=True,
        )

    def forward(
        self,
        input_ids,
        attention_mask,
        labels,
    ):
        # 让 loss 确实依赖可训练参数。
        loss = (
            self.adapter_weight
            - 1.0
        ) ** 2

        # 把输入纳入图，但不改变 loss 数值。
        loss = loss + (
            input_ids.float().sum()
            + attention_mask.float().sum()
            + labels[labels != -100].float().sum()
        ) * 0.0

        return SimpleNamespace(
            loss=loss
        )


def main():
    tokenizer = ToyTokenizer()

    inputs, labels = prepare_training_sample(
        tokenizer,
        "什么是LoRA？",
        "LoRA是一种参数高效微调方法。",
    )

    print("input_ids:", inputs["input_ids"])
    print("labels:", labels)

    assert tuple(
        inputs["input_ids"].shape
    ) == (1, 5)

    assert tuple(labels.shape) == (1, 5)

    assert labels.tolist() == [
        [-100, -100, -100, 13, 14]
    ]

    model = ToyModel()

    optimizer = build_optimizer(
        model,
        lr=0.1,
    )

    optimizer_params = []

    for group in optimizer.param_groups:
        optimizer_params.extend(
            group["params"]
        )

    assert any(
        parameter is model.adapter_weight
        for parameter in optimizer_params
    )

    assert not any(
        parameter is model.frozen
        for parameter in optimizer_params
    )

    before = (
        model.adapter_weight
        .detach()
        .clone()
    )

    loss_value = train_one_step(
        model,
        inputs,
        labels,
        optimizer,
    )

    after = (
        model.adapter_weight
        .detach()
        .clone()
    )

    print("one-step loss:", loss_value)
    print(
        "adapter weight changed:",
        not torch.equal(before, after),
    )

    assert isinstance(loss_value, float)
    assert not torch.equal(before, after)

    samples = [
        {
            "instruction": "A",
            "response": "B",
        },
        {
            "instruction": "C",
            "response": "D",
        },
    ]

    history = train(
        model,
        tokenizer,
        samples,
        epochs=2,
    )

    print("history:", history)

    assert isinstance(history, list)
    assert len(history) == 2

    assert all(
        isinstance(value, float)
        for value in history
    )

    print(
        "\nPASS：SFT labels mask、AdamW、"
        "Forward / Backward / Step 与多 Epoch 训练均已跑通。"
    )


if __name__ == "__main__":
    main()
