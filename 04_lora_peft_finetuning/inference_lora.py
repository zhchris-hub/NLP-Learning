from pathlib import Path

import torch

from transformers import(
    AutoModelForCausalLM,
    AutoTokenizer
)

from peft import PeftModel

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

BASE_DIR = Path(__file__).resolve().parent

ADAPTER_DIR = (
    BASE_DIR / "outputs" / "toy_lora_adapter"
)

def load_lora_model():
    tokenizer = AutoTokenizer.from_pretrained(
        ADAPTER_DIR
    )

    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME
    )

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
    model.eval()

    messages = []

    system_message = {
        "role":"system",
        "content":"你是一个有帮助的问答助手。"
    }

    user_message = {
        "role":"user",
        "content":question        
    }

    messages.append(system_message)
    messages.append(user_message)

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

    generated_ids = outputs[0][input_length:]

    answer = tokenizer.decode(
        generated_ids,
        skip_special_tokens=True
    )

    return answer


def main():
    tokenizer, model = load_lora_model()

    question = "请用一句话解释什么是loRA。"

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