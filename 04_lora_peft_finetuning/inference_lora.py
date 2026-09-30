"""Project 03: reload a saved LoRA Adapter and run inference.

这里故意重新加载一个干净的 Base Qwen，
再把磁盘中的 LoRA Adapter 挂回去，
用来验证 Adapter 可以独立保存、重新加载和推理。
"""

from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

BASE_DIR = Path(__file__).resolve().parent

ADAPTER_DIR = (
    BASE_DIR
    / "outputs"
    / "toy_lora_adapter"
)


def load_lora_model():
    """重新加载 Tokenizer、Base Model 和训练后的 LoRA Adapter。"""
    tokenizer = AutoTokenizer.from_pretrained(
        ADAPTER_DIR
    )

    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME
    )

    # PeftModel.from_pretrained():
    #   1. 读取 adapter_config.json；
    #   2. 在 Base Model 对应层重新创建 LoRA A/B；
    #   3. 从 adapter_model.safetensors 加载训练后的 A/B 权重。
    model = PeftModel.from_pretrained(
        base_model,
        ADAPTER_DIR
    )

    return tokenizer, model


def generate_answer(
    model,
    tokenizer,
    question
):
    """使用重新加载的 Base + LoRA Adapter 生成回答。"""
    model.eval()

    messages = []

    system_message = {
        "role": "system",
        "content": "你是一个有帮助的问答助手。"
    }

    user_message = {
        "role": "user",
        "content": question
    }

    messages.append(system_message)
    messages.append(user_message)

    # 推理时没有标准 Assistant 答案，
    # 所以 add_generation_prompt=True，提示模型从 Assistant 位置开始生成。
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = tokenizer(
        text,
        return_tensors="pt",
        add_special_tokens=False
    )

    device = next(model.parameters()).device
    inputs = inputs.to(device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=80
        )

    input_length = inputs["input_ids"].shape[1]

    # generate() 返回“原输入 tokens + 新生成 tokens”，
    # 所以切掉前面的 Prompt，只保留新答案。
    generated_ids = outputs[0][input_length:]

    answer = tokenizer.decode(
        generated_ids,
        skip_special_tokens=True
    )

    return answer


def main():
    tokenizer, model = load_lora_model()

    question = "请用一句话解释什么是LoRA。"

    answer = generate_answer(
        model,
        tokenizer,
        question
    )

    print("\nQuestion:")
    print(question)

    print("\nAnswer:")
    print(answer)


if __name__ == "__main__":
    main()
