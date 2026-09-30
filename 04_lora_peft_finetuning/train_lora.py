"""Project 03: minimal LoRA / PEFT supervised fine-tuning.

这个文件负责：
1. 加载 Qwen Base Model。
2. 检查真实 Attention 权重。
3. 将 LoRA 挂到 q_proj / v_proj。
4. 验证 Base W 冻结、LoRA A/B 可训练。
5. 构造 SFT input_ids / labels。
6. 手写最小训练循环。
7. 保存 LoRA Adapter。
"""

from pathlib import Path

import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer


MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"


def count_parameters(model):
    """统计总参数量和可训练参数量。"""
    total = 0
    trainable = 0

    for parameter in model.parameters():
        parameter_count = parameter.numel()

        total += parameter_count

        if parameter.requires_grad:
            trainable += parameter_count

    return total, trainable


def inspect_attention_weights(model):
    """查看第 0 层 Attention 的 q/k/v/o projection 权重结构。"""
    for name, parameter in model.named_parameters():
        if "model.layers.0.self_attn" in name:
            if (
                "q_proj.weight" in name
                or "k_proj.weight" in name
                or "v_proj.weight" in name
                or "o_proj.weight" in name
            ):
                print("\nname:", name)
                print("shape:", parameter.shape)
                print("numel:", parameter.numel())
                print("requires_grad:", parameter.requires_grad)


def inspect_lora_weights(model):
    """查看第 0 层 Attention 中真实的 LoRA A/B 参数。"""
    for name, parameter in model.named_parameters():
        if "model.layers.0.self_attn" in name:
            if (
                "lora_A" in name
                or "lora_B" in name
            ):
                print("\nname:", name)
                print("shape:", parameter.shape)
                print("numel:", parameter.numel())
                print("requires_grad:", parameter.requires_grad)


def inspect_base_weights_after_lora(model):
    """确认挂载 LoRA 后，原 q_proj / v_proj Base 权重已经被冻结。"""
    for name, parameter in model.named_parameters():
        if "model.layers.0.self_attn" in name:
            if (
                "q_proj.base_layer.weight" in name
                or "v_proj.base_layer.weight" in name
            ):
                print("\nname:", name)
                print("shape:", parameter.shape)
                print("requires_grad:", parameter.requires_grad)


def inspect_lora_gradients(model):
    """调试辅助：在 backward 后查看第 0 层 LoRA A/B 的梯度大小。"""
    for name, parameter in model.named_parameters():
        if "model.layers.0.self_attn" in name:
            if (
                "lora_A" in name
                or "lora_B" in name
            ):
                print("\nname:", name)

                if parameter.grad is None:
                    print("gradient: None")
                else:
                    print(
                        "gradient norm:",
                        parameter.grad.norm().item()
                    )


def prepare_training_sample(
    tokenizer,
    instruction,
    response
):
    """把一条 instruction-response 转成最小 SFT 输入。

    返回：
        full_inputs:
            BatchEncoding，包含 input_ids / attention_mask。

        labels:
            Tensor [1, T]。
            Prompt 部分被设置为 -100，只监督 Assistant Response。
    """
    full_messages = []

    system_message = {
        "role": "system",
        "content": "你是一个有帮助的问答助手。"
    }

    user_message = {
        "role": "user",
        "content": instruction
    }

    assistant_message = {
        "role": "assistant",
        "content": response
    }

    full_messages.append(system_message)
    full_messages.append(user_message)
    full_messages.append(assistant_message)

    # 完整训练文本已经包含标准答案。
    full_text = tokenizer.apply_chat_template(
        full_messages,
        tokenize=False,
        add_generation_prompt=False
    )

    # 单独构造 Prompt，用它计算 Assistant 答案从哪个 token 开始。
    prompt_messages = []
    prompt_messages.append(system_message)
    prompt_messages.append(user_message)

    prompt_text = tokenizer.apply_chat_template(
        prompt_messages,
        tokenize=False,
        add_generation_prompt=True
    )

    full_inputs = tokenizer(
        full_text,
        return_tensors="pt",
        add_special_tokens=False
    )

    prompt_inputs = tokenizer(
        prompt_text,
        return_tensors="pt",
        add_special_tokens=False
    )

    labels = full_inputs["input_ids"].clone()

    prompt_length = prompt_inputs["input_ids"].shape[1]

    # -100 表示该位置不参与 Causal LM Loss。
    labels[:, :prompt_length] = -100

    return full_inputs, labels


def build_optimizer(model):
    """只把 requires_grad=True 的 LoRA 参数交给 AdamW。"""
    trainable_parameters = []

    for parameter in model.parameters():
        if parameter.requires_grad:
            trainable_parameters.append(parameter)

    optimizer = torch.optim.AdamW(
        trainable_parameters,
        lr=1e-4
    )

    return optimizer


def train_one_step(
    model,
    inputs,
    labels,
    optimizer
):
    """完成一次 LoRA SFT：Forward -> Loss -> Backward -> Step。"""
    model.train()

    device = next(model.parameters()).device

    input_ids = inputs["input_ids"].to(device)
    attention_mask = inputs["attention_mask"].to(device)
    labels = labels.to(device)

    optimizer.zero_grad()

    outputs = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        labels=labels
    )

    loss = outputs.loss

    loss.backward()

    # 如需复习梯度，可临时打开：
    # inspect_lora_gradients(model)

    optimizer.step()

    return loss.item()


def train(
    model,
    tokenizer,
    training_samples,
    epochs=2
):
    """用少量 toy instruction-response 跑一个最小多 Epoch SFT。"""
    optimizer = build_optimizer(model)

    for epoch in range(epochs):
        print(
            "\nEpoch:",
            epoch + 1
        )

        total_loss = 0.0

        for sample in training_samples:
            inputs, labels = prepare_training_sample(
                tokenizer,
                sample["instruction"],
                sample["response"]
            )

            loss = train_one_step(
                model,
                inputs,
                labels,
                optimizer
            )

            total_loss += loss

            print(
                "instruction:",
                sample["instruction"]
            )

            print(
                "loss:",
                loss
            )

        average_loss = (
            total_loss / len(training_samples)
        )

        print(
            "average_loss:",
            average_loss
        )


def save_adapter(
    model,
    tokenizer,
    output_dir
):
    """保存 PEFT Adapter 和本项目使用的 Tokenizer。"""
    model.save_pretrained(
        output_dir
    )

    tokenizer.save_pretrained(
        output_dir
    )


def main():
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME
    )

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME
    )

    print("\nBefore LoRA:")

    total, trainable = count_parameters(model)
    trainable_ratio = 100 * trainable / total

    print("total_parameters:", total)
    print("trainable_parameters:", trainable)
    print("trainable_ratio:", trainable_ratio, "%")

    print("\nAttention weights:")
    inspect_attention_weights(model)

    # LoRA 只挂在 q_proj / v_proj。
    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=[
            "q_proj",
            "v_proj"
        ],
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.CAUSAL_LM
    )

    model = get_peft_model(
        model,
        lora_config
    )

    print("\nAfter LoRA:")

    total, trainable = count_parameters(model)
    trainable_ratio = 100 * trainable / total

    print("total_parameters:", total)
    print("trainable_parameters:", trainable)
    print("trainable_ratio:", trainable_ratio, "%")

    print("\nLoRA weights:")
    inspect_lora_weights(model)

    print("\nBase weights after LoRA:")
    inspect_base_weights_after_lora(model)

    training_samples = [
        {
            "instruction": "请用一句话解释什么是RAG。",
            "response": "RAG通过检索外部资料并将其作为上下文，帮助生成模型回答问题。"
        },
        {
            "instruction": "请用一句话解释什么是LoRA。",
            "response": "LoRA通过训练低秩增量矩阵，在冻结原模型大部分参数的情况下实现参数高效微调。"
        },
        {
            "instruction": "请用一句话解释什么是Transformer。",
            "response": "Transformer通过注意力机制建模序列中不同位置之间的关系。"
        },
        {
            "instruction": "请用一句话解释什么是Embedding。",
            "response": "Embedding将离散对象映射为连续的稠密向量表示。"
        }
    ]

    train(
        model,
        tokenizer,
        training_samples,
        epochs=2
    )

    base_dir = Path(__file__).resolve().parent

    output_dir = (
        base_dir
        / "outputs"
        / "toy_lora_adapter"
    )

    save_adapter(
        model,
        tokenizer,
        output_dir
    )

    print(
        "\nAdapter saved to:",
        output_dir
    )


if __name__ == "__main__":
    main()
