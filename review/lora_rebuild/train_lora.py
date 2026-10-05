"""LoRA 重建 · 第二块：SFT 数据 + Training。

目标：
instruction / response
    -> Chat Template
    -> input_ids / labels
    -> Prompt labels = -100
    -> LoRA Model Forward
    -> loss
    -> backward
    -> optimizer.step
    -> 多样本、多 Epoch
    -> 保存 Adapter
"""

from pathlib import Path

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
)

from attach_lora import (
    MODEL_NAME,
    attach_lora,
)


TRAINING_SAMPLES = [
    {
        "instruction": "请用一句话解释什么是RAG。",
        "response": "RAG通过检索外部资料并将其作为上下文，帮助生成模型回答问题。",
    },
    {
        "instruction": "请用一句话解释什么是LoRA。",
        "response": "LoRA通过训练低秩增量矩阵，在冻结原模型大部分参数的情况下实现参数高效微调。",
    },
    {
        "instruction": "请用一句话解释什么是Transformer。",
        "response": "Transformer通过注意力机制建模序列中不同位置之间的关系。",
    },
    {
        "instruction": "请用一句话解释什么是Embedding。",
        "response": "Embedding将离散对象映射为连续的稠密向量表示。",
    },
]


def prepare_training_sample(
    tokenizer,
    instruction,
    response,
):
    """把一条 instruction-response 转成最小 SFT 输入。

    返回：
        inputs:
            包含 input_ids / attention_mask

        labels:
            Tensor [1, T]
            Prompt 部分为 -100，
            Assistant Response 部分保留真实 token id。
    """

    # TODO 1：
    # 创建三个 message：
    # system / user / assistant
    #
    # full_messages:
    # system + user + assistant
    #
    # prompt_messages:
    # system + user

    full_messages = []
    prompt_messages = []
    system_message = {
        "role":"system",
        "content":"你是一个有帮助的问答助手",
    }

    user_message = {
        "role":"user",
        "content":instruction
    }

    assistent_message = {
        "role":"assistant",
        "content":response
    }

    full_messages.append(system_message)
    full_messages.append(user_message)
    full_messages.append(assistent_message)

    prompt_messages.append(system_message)
    prompt_messages.append(user_message)
    # TODO 2：
    # full_text：
    # apply_chat_template(
    #     full_messages,
    #     tokenize=False,
    #     add_generation_prompt=False,
    # )

    full_text = tokenizer.apply_chat_template(
        full_messages,
        tokenize=False,
        add_generation_prompt=False,
    )

    # TODO 3：
    # prompt_text：
    # apply_chat_template(
    #     prompt_messages,
    #     tokenize=False,
    #     add_generation_prompt=True,
    # )
    prompt_text = tokenizer.apply_chat_template(
        prompt_messages,
        tokenize=False,
        add_generation_prompt=True
    )    

    # TODO 4：
    # 分别 tokenizer(full_text) / tokenizer(prompt_text)
    #
    # 参数：
    # return_tensors="pt"
    # add_special_tokens=False

    full_inputs = tokenizer(
        full_text,
        return_tensors="pt",
        add_special_tokens=False,
    )

    prompt_inputs = tokenizer(
        prompt_text,
        return_tensors="pt",
        add_special_tokens=False,
    )

    # TODO 5：
    # labels = full_inputs["input_ids"].clone()

    labels = full_inputs["input_ids"].clone()
    
    # TODO 6：
    # prompt_length =
    # prompt_inputs["input_ids"].shape[1]

    prompt_length = prompt_inputs["input_ids"].shape[1]

    # TODO 7：
    # labels[:, :prompt_length] = -100

    labels[:,:prompt_length] = -100

    # TODO 8：
    # return full_inputs, labels

    return full_inputs, labels


def build_optimizer(
    model,
    lr=1e-4,
):
    """只把 requires_grad=True 的参数交给 AdamW。"""

    # TODO 9：
    # 遍历 model.parameters()
    #
    # 把 parameter.requires_grad == True
    # 的参数加入列表。
    #
    # TODO 10：
    # torch.optim.AdamW(
    #     trainable_parameters,
    #     lr=lr,
    # )
    #
    # return optimizer
    trainable_parameters = []

    for parameter in model.parameters():
        if parameter.requires_grad:
            trainable_parameters.append(parameter)

    optimizer = torch.optim.AdamW(
        trainable_parameters,
        lr=lr,
    )

    return optimizer


def train_one_step(
    model,
    inputs,
    labels,
    optimizer,
):
    """完成一次 LoRA SFT Step，并返回 Python float loss。"""

    # TODO 11：
    # model.train()
    model.train()
    # TODO 12：
    # device = next(model.parameters()).device
    #
    # 把：
    # input_ids
    # attention_mask
    # labels
    # 搬到 device。

    device = next(model.parameters()).device
    input_ids = inputs["input_ids"].to(device)
    attention_mask = inputs["attention_mask"].to(device)
    labels = labels.to(device)

    # TODO 13：
    # optimizer.zero_grad()

    optimizer.zero_grad()
    
    # TODO 14：
    # model(
    #     input_ids=...,
    #     attention_mask=...,
    #     labels=...,
    # )
    #
    # 得到 outputs。

    outputs = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        labels=labels,
    )

    # TODO 15：
    # loss = outputs.loss
    # loss.backward()
    # optimizer.step()

    loss = outputs.loss
    loss.backward()
    optimizer.step()

    # TODO 16：
    # return loss.item()

    return loss.item()

def train(
    model,
    tokenizer,
    training_samples,
    epochs=2,
):
    """训练多个样本、多个 Epoch，并返回 history: list[float]。"""

    # TODO 17：
    # optimizer = build_optimizer(model)

    optimizer = build_optimizer(model)

    # TODO 18：
    # history = []

    history = []

    # TODO 19：
    # for epoch in range(epochs):
    #     total_loss = 0.0
    #
    #     for sample in training_samples:
    #         prepare_training_sample(...)
    #         train_one_step(...)
    #         累加 loss
    #
    #     average_loss =
    #         total_loss / len(training_samples)
    #
    #     history.append(average_loss)
    #     打印 epoch / average_loss

    for epoch in range(epochs):
        total_loss = 0.0

        for sample in training_samples:
            full_inputs, labels = prepare_training_sample(
                tokenizer,
                sample["instruction"],
                sample["response"]
            )
            loss = train_one_step(
                model,
                full_inputs,
                labels,
                optimizer,
            )

            total_loss += loss
        average_loss = total_loss / len(training_samples)
        history.append(average_loss)

    # TODO 20：
    # return history

    return history



def save_adapter(
    model,
    tokenizer,
    output_dir,
):
    """保存 PEFT Adapter 与 tokenizer。"""

    # TODO 21：
    # model.save_pretrained(output_dir)
    # tokenizer.save_pretrained(output_dir)

    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)


def main():
    """真实 Qwen LoRA 训练入口。"""

    # TODO 22：
    # 加载 tokenizer：
    # AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME
    )
    # TODO 23：
    # 加载 Base Qwen：
    # AutoModelForCausalLM.from_pretrained(MODEL_NAME)
    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME
    )
    # TODO 24：
    # 调用 attach_lora(base_model)

    model = attach_lora(base_model)

    # TODO 25：
    # 调用 train(
    #     model,
    #     tokenizer,
    #     TRAINING_SAMPLES,
    #     epochs=2,
    # )

    history = train(
        model,
        tokenizer,
        TRAINING_SAMPLES,
        epochs=2,
    )

    # TODO 26：
    # output_dir：
    #
    # Path(__file__).resolve().parent
    # / "outputs"
    # / "toy_lora_adapter"

    output_dir = Path(__file__).resolve().parent / "outputs" / "toy_lora_adapter"

    # TODO 27：
    # save_adapter(...)
    #
    # 最后打印 history 和 output_dir。

    save_adapter(
        model,
        tokenizer,
        output_dir
    )

    print("history:",history)
    print("output:",output_dir)

if __name__ == "__main__":
    main()
