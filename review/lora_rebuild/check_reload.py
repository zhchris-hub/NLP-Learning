"""LoRA 重建 · 第三块快速检查。

不下载 Qwen，也不需要真实 Adapter。
通过 Toy / Mock 检查：
- save_adapter 是否调用 save_pretrained
- load_lora_model 的 Base + Adapter 组合流程
- generate_answer 是否正确切掉 Prompt tokens
"""

import tempfile
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn

import inference_lora
from inference_lora import (
    generate_answer,
    load_lora_model,
)
from train_lora import save_adapter


class ToySavable:
    def __init__(self):
        self.saved_to = None

    def save_pretrained(self, output_dir):
        self.saved_to = Path(output_dir)


class ToyBatch(dict):
    def to(self, device):
        for key, value in self.items():
            self[key] = value.to(device)

        return self


class ToyTokenizer:
    def __init__(self):
        self.messages = None
        self.decoded_ids = None

    def apply_chat_template(
        self,
        messages,
        tokenize=False,
        add_generation_prompt=False,
    ):
        self.messages = messages

        assert tokenize is False
        assert add_generation_prompt is True

        return "CHAT_TEXT"

    def __call__(
        self,
        text,
        return_tensors=None,
        add_special_tokens=None,
    ):
        assert text == "CHAT_TEXT"
        assert return_tensors == "pt"
        assert add_special_tokens is False

        return ToyBatch(
            {
                "input_ids": torch.tensor(
                    [[10, 11, 12]],
                    dtype=torch.long,
                ),
                "attention_mask": torch.tensor(
                    [[1, 1, 1]],
                    dtype=torch.long,
                ),
            }
        )

    def decode(
        self,
        token_ids,
        skip_special_tokens=False,
    ):
        self.decoded_ids = token_ids.tolist()

        assert skip_special_tokens is True

        return "LoRA 测试回答"


class ToyGenerator(nn.Module):
    def __init__(self):
        super().__init__()

        self.anchor = nn.Parameter(
            torch.zeros(1),
            requires_grad=False,
        )

    def generate(
        self,
        input_ids,
        attention_mask,
        max_new_tokens,
    ):
        assert max_new_tokens == 80

        new_tokens = torch.tensor(
            [[901, 902]],
            dtype=torch.long,
            device=input_ids.device,
        )

        return torch.cat(
            [input_ids, new_tokens],
            dim=1,
        )


def check_save_adapter():
    toy_model = ToySavable()
    toy_tokenizer = ToySavable()

    with tempfile.TemporaryDirectory() as temp_dir:
        output_dir = Path(temp_dir) / "adapter"

        save_adapter(
            toy_model,
            toy_tokenizer,
            output_dir,
        )

        assert toy_model.saved_to == output_dir
        assert toy_tokenizer.saved_to == output_dir


def check_load_lora_model():
    fake_tokenizer = object()
    fake_base_model = object()
    fake_peft_model = object()

    adapter_dir = Path("fake_adapter")

    with (
        patch.object(
            inference_lora.AutoTokenizer,
            "from_pretrained",
            return_value=fake_tokenizer,
        ) as tokenizer_loader,
        patch.object(
            inference_lora.AutoModelForCausalLM,
            "from_pretrained",
            return_value=fake_base_model,
        ) as base_loader,
        patch.object(
            inference_lora.PeftModel,
            "from_pretrained",
            return_value=fake_peft_model,
        ) as peft_loader,
    ):
        tokenizer, model = load_lora_model(
            adapter_dir
        )

    tokenizer_loader.assert_called_once_with(
        adapter_dir
    )

    base_loader.assert_called_once_with(
        inference_lora.MODEL_NAME
    )

    peft_loader.assert_called_once_with(
        fake_base_model,
        adapter_dir,
    )

    assert tokenizer is fake_tokenizer
    assert model is fake_peft_model


def check_generate_answer():
    tokenizer = ToyTokenizer()
    model = ToyGenerator()

    answer = generate_answer(
        model,
        tokenizer,
        "什么是LoRA？",
    )

    assert isinstance(
        tokenizer.messages,
        list,
    )

    assert len(tokenizer.messages) == 2

    assert (
        tokenizer.messages[1]["content"]
        == "什么是LoRA？"
    )

    # 原输入是 3 tokens，
    # generate() 追加 [901, 902]。
    # generate_answer() 应只 decode 新生成部分。
    assert tokenizer.decoded_ids == [901, 902]

    assert answer == "LoRA 测试回答"


def main():
    check_save_adapter()
    check_load_lora_model()
    check_generate_answer()

    print(
        "PASS：Adapter 保存、Base + Adapter 重载流程、"
        "Generate / Prompt 切片 / Decode 均已跑通。"
    )

    print(
        "最后再运行真实 train_lora.py 保存 Adapter，"
        "随后运行 inference_lora.py 验证真实 Qwen + Adapter。"
    )


if __name__ == "__main__":
    main()
