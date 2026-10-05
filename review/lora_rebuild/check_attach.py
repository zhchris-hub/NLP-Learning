"""LoRA 重建 · 第一块检查。

这个检查会真实加载 Qwen2.5-0.5B-Instruct。
如果本机没有缓存，首次运行可能需要从 Hugging Face 下载模型。

检查：
- LoRA 前后可训练参数比例
- q_proj / v_proj 的 LoRA A/B shape
- Base q_proj / v_proj 权重是否被冻结
"""

from transformers import AutoModelForCausalLM

from attach_lora import (
    MODEL_NAME,
    attach_lora,
    count_parameters,
)


def find_parameter(model, required_parts):
    for name, parameter in model.named_parameters():
        if all(part in name for part in required_parts):
            return name, parameter

    raise AssertionError(
        f"没有找到同时包含这些片段的参数：{required_parts}"
    )


def main():
    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME
    )

    before_total, before_trainable = count_parameters(
        base_model
    )

    print("Before LoRA:")
    print("total:", before_total)
    print("trainable:", before_trainable)

    assert before_total > 0
    assert before_trainable == before_total

    model = attach_lora(base_model)

    after_total, after_trainable = count_parameters(
        model
    )

    print("\nAfter LoRA:")
    print("total:", after_total)
    print("trainable:", after_trainable)
    print(
        "ratio:",
        100 * after_trainable / after_total,
        "%",
    )

    assert after_total > before_total
    assert 0 < after_trainable < after_total
    assert (
        after_trainable / after_total
        < 0.01
    ), "LoRA 可训练参数比例应远小于 1%。"

    checks = [
        (
            [
                "model.layers.0.self_attn.q_proj",
                "lora_A",
            ],
            (8, 896),
            True,
        ),
        (
            [
                "model.layers.0.self_attn.q_proj",
                "lora_B",
            ],
            (896, 8),
            True,
        ),
        (
            [
                "model.layers.0.self_attn.v_proj",
                "lora_A",
            ],
            (8, 896),
            True,
        ),
        (
            [
                "model.layers.0.self_attn.v_proj",
                "lora_B",
            ],
            (128, 8),
            True,
        ),
        (
            [
                "model.layers.0.self_attn.q_proj",
                "base_layer.weight",
            ],
            (896, 896),
            False,
        ),
        (
            [
                "model.layers.0.self_attn.v_proj",
                "base_layer.weight",
            ],
            (128, 896),
            False,
        ),
    ]

    print("\nLayer 0 parameters:")

    for required_parts, expected_shape, expected_trainable in checks:
        name, parameter = find_parameter(
            model,
            required_parts,
        )

        print(
            name,
            tuple(parameter.shape),
            parameter.requires_grad,
        )

        assert tuple(parameter.shape) == expected_shape
        assert (
            parameter.requires_grad
            is expected_trainable
        )

    print(
        "\nPASS：Base W 已冻结，LoRA A/B 已挂载并可训练。"
    )


if __name__ == "__main__":
    main()
