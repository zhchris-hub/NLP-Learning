"""LoRA 重建 · 第三块：Adapter 重载 + 推理。

真实流程：
保存后的 Adapter
    +
重新加载的 Base Qwen
    -> PeftModel.from_pretrained(...)
    -> LoRA Model
    -> generate()
    -> Answer
"""

from pathlib import Path

import torch
from peft import PeftModel
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
)


MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

BASE_DIR = Path(__file__).resolve().parent

ADAPTER_DIR = (
    BASE_DIR
    / "outputs"
    / "toy_lora_adapter"
)


def load_lora_model(
    adapter_dir=ADAPTER_DIR,
):
    """重新加载 tokenizer、干净 Base Qwen 和 LoRA Adapter。"""

    # TODO 1：
    # tokenizer =
    # AutoTokenizer.from_pretrained(adapter_dir)
    #
    # 因为训练阶段已经把 tokenizer
    # 一起保存到了 Adapter 目录。

    # TODO 2：
    # base_model =
    # AutoModelForCausalLM.from_pretrained(
    #     MODEL_NAME
    # )

    # TODO 3：
    # model = PeftModel.from_pretrained(
    #     base_model,
    #     adapter_dir,
    # )

    # TODO 4：
    # return tokenizer, model

    raise NotImplementedError(
        "TODO：完成 Base Qwen + Adapter 重载。"
    )


def generate_answer(
    model,
    tokenizer,
    question,
):
    """使用重新加载的 LoRA Model 生成回答。"""

    # TODO 5：
    # model.eval()

    # TODO 6：
    # 构造：
    # system_message
    # user_message
    #
    # messages = [
    #     system_message,
    #     user_message,
    # ]

    # TODO 7：
    # apply_chat_template(
    #     messages,
    #     tokenize=False,
    #     add_generation_prompt=True,
    # )
    #
    # 得到 text: str。

    # TODO 8：
    # tokenizer(
    #     text,
    #     return_tensors="pt",
    #     add_special_tokens=False,
    # )
    #
    # 得到 inputs。

    # TODO 9：
    # device = next(model.parameters()).device
    # inputs = inputs.to(device)

    # TODO 10：
    # with torch.no_grad():
    #     outputs = model.generate(
    #         **inputs,
    #         max_new_tokens=80,
    #     )

    # TODO 11：
    # input_length =
    # inputs["input_ids"].shape[1]
    #
    # generated_ids =
    # outputs[0][input_length:]

    # TODO 12：
    # tokenizer.decode(
    #     generated_ids,
    #     skip_special_tokens=True,
    # )
    #
    # return answer

    raise NotImplementedError(
        "TODO：完成 LoRA 模型推理。"
    )


def main():
    # TODO 13：
    # tokenizer, model =
    # load_lora_model()

    # TODO 14：
    # question =
    # "请用一句话解释什么是LoRA。"

    # TODO 15：
    # answer =
    # generate_answer(...)

    # TODO 16：
    # 打印 question / answer。

    raise NotImplementedError(
        "TODO：完成 Adapter 重载与推理主入口。"
    )


if __name__ == "__main__":
    main()
