"""Project 03: minimal LoRA fine-tuning skeleton.

当前阶段：
1. 加载 Qwen Base Model。
2. 检查 Attention 中真实的 Q/K/V/O 权重矩阵。
3. 将 LoRA 挂到 q_proj / v_proj。
4. 检查 Base 权重与 LoRA A/B 的参数状态。
5. 构造一条最小 SFT 训练样本，并对 Prompt 部分做 labels mask。
"""

from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model, TaskType
import torch
from pathlib import Path
MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"


# 功能：
# 统计整个模型的参数总量，以及其中真正允许反向传播更新的参数量。
# total 会统计所有 Parameter；trainable 只统计 requires_grad=True 的 Parameter。
# 之后可以用这个函数直观看 LoRA 前后 trainable parameters 的变化。
def count_parameters(model):
    total = 0
    trainable = 0

    for parameter in model.parameters():
        parameter_count = parameter.numel()

        total += parameter_count

        if parameter.requires_grad:
            trainable += parameter_count

    return total, trainable


# 功能：
# 查看 Qwen 第 0 个 Transformer Layer 中 Attention 的四个投影权重矩阵。
# q_proj / k_proj / v_proj / o_proj 分别对应 W_Q / W_K / W_V / W_O。
# 这里打印 shape、参数量和 requires_grad，目的是把公式中的 W 和真实模型参数对应起来。
def inspect_attention_weights(model):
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


# 功能：
# 在 get_peft_model() 之后，查看第 0 层 Attention 中新增加的 LoRA A/B 参数。
# 理论上：
#   q_proj: A [r, in_features], B [out_features, r]
#   v_proj: A [r, in_features], B [out_features, r]
# 并确认这些 LoRA 参数的 requires_grad=True，也就是真正参与训练的参数。
def inspect_lora_weights(model):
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


# 功能：
# LoRA 挂载后，再检查原来的 q_proj / v_proj Base 权重。
# 这里重点确认原 W 仍然存在，但 requires_grad=False，
# 也就是 Base Model 权重被冻结，只训练额外增加的 LoRA A/B。
def inspect_base_weights_after_lora(model):
    for name, parameter in model.named_parameters():
        if "model.layers.0.self_attn" in name:
            if (
                "q_proj.base_layer.weight" in name
                or "v_proj.base_layer.weight" in name
            ):
                print("\nname:", name)
                print("shape:", parameter.shape)
                print("requires_grad:", parameter.requires_grad)


# 功能：
# 把一条 {"instruction": ..., "response": ...} 样本
# 组织成 Chat/Instruct 模型使用的 system / user / assistant 对话结构。
# 返回值是 list[dict]，此时仍然只是 Python 数据，还没有 tokenize。
#
# 当前主训练流程暂时没有直接调用这个函数；
# 保留它用于单独理解“普通样本 -> messages”的结构变化。
def build_training_messages(sample):
    messages = []

    system_message = {
        "role": "system",
        "content": "你是一个有帮助的问答助手"
    }

    user_message = {
        "role": "user",
        "content": sample["instruction"]
    }

    assistant_message = {
        "role": "assistant",
        "content": sample["response"]
    }

    messages.append(system_message)
    messages.append(user_message)
    messages.append(assistant_message)

    return messages


# 功能：
# 把一条 instruction + response 转换成最小 SFT 所需的模型输入。
#
# 数据流：
#   instruction / response: str
#       ↓
#   full_messages / prompt_messages: list[dict]
#       ↓ apply_chat_template
#   full_text / prompt_text: str
#       ↓ tokenizer
#   input_ids / attention_mask: Tensor [1, T]
#       ↓
#   labels: Tensor [1, T]
#
# full_text 包含 system + user + assistant 正确答案；
# prompt_text 只包含 system + user + assistant 开始标记。
#
# prompt_length 用来确定“真正答案从哪里开始”。
# labels 中 Prompt 部分被改成 -100，因此这些位置不会参与 Loss；
# Assistant Response 部分仍保留真实 token id，作为监督学习目标。
def prepare_training_sample(
    tokenizer,
    instruction,
    response
):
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

    # 完整训练文本已经包含 Assistant 正确答案，
    # 因此这里不需要额外添加 generation prompt。
    full_text = tokenizer.apply_chat_template(
        full_messages,
        tokenize=False,
        add_generation_prompt=False
    )

    prompt_messages = []

    prompt_messages.append(system_message)
    prompt_messages.append(user_message)

    # Prompt 只包含 system + user。
    # add_generation_prompt=True 会补上“现在轮到 Assistant 回答”的开始标记，
    # 方便计算答案开始之前一共有多少个 token。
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

    # labels 最开始复制完整 input_ids。
    # clone() 的目的是后面修改 labels 时，不影响模型真正的 input_ids。
    labels = full_inputs["input_ids"].clone()

    # shape = [batch_size, sequence_length]
    # shape[1] 就是 Prompt 的 token 数量。
    prompt_length = prompt_inputs["input_ids"].shape[1]

    # -100 是 CrossEntropyLoss 默认忽略的 label。
    # 因此 System + User + Assistant 开始标记只作为上下文输入，
    # 不参与 Loss；只有真正的 Assistant Response 参与监督学习。
    labels[:, :prompt_length] = -100

    return full_inputs, labels


def build_optimizer(model):
    trainable_parameters = []

    for parameter in model.parameters():
        if parameter.requires_grad:
            trainable_parameters.append(parameter)

    optimizer = torch.optim.AdamW(
        trainable_parameters,
        lr=1e-4
    )

    return optimizer

def one_step(
    model,
    inputs,
    labels,
    optimizer
):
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

    #inspect_lora_gradients(model)

    optimizer.step()

    return loss.item()

def inspect_lora_gradients(model):

    for name, parameter in model.named_parameters():
        if "model.layers.0.self_attn" in name:

            if(
                "lora_A" in name
                or "lora_B" in name
            ):
                print("\nname:", name)

                if parameter.grad is None:
                    print("gradient:None")

                else:
                    print(
                        "gradient norm:",
                        parameter.grad.norm().item()
                    )

def train(
    model,
    tokenizer,
    training_samples,
    epochs=2
):
    optimizer = build_optimizer(model)

    for epoch in range(epochs):
        print(
            "\nEpoch:",
            epoch + 1
        )

        total_loss = 0

        for sample in training_samples:
            inputs, labels = prepare_training_sample(
                tokenizer,
                sample["instruction"],
                sample["response"]
            )

            loss = one_step(
                model,
                inputs,
                labels,
                optimizer
            )

            total_loss += loss

            print(
                "instructions:",
                sample["instruction"]
            )

            print(
                "loss:",
                loss
            )

        average_loss = total_loss/len(training_samples)

        print(
            "average_loss:",
            average_loss
        )


def save_adapter(
    model,
    tokenizer,
    output_dir
):
    model.save_pretrained(
        output_dir
    )

    tokenizer.save_pretrained(
        output_dir
    )



# 功能：
# 串起当前 Project 03 已完成的所有阶段：
#   加载 Base Model
#   -> 检查 LoRA 前参数
#   -> 查看真实 Attention 权重
#   -> 创建并挂载 LoRA
#   -> 检查 LoRA 后参数
#   -> 检查 Base W 与 LoRA A/B
#   -> 构造并检查一条最小 SFT 训练样本
#
# 下一阶段会继续在这里接入：
#   model forward -> loss -> backward -> optimizer.step()
def main():
    # P3-1: load tokenizer and base model
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME
    )

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME
    )

    # P3-2: inspect original trainable parameters
    print("\nBefore LoRA:")

    total, trainable = count_parameters(model)

    print("\ntotal_parameters: ", total)
    print("\ntrainable_parameters: ", trainable)

    trainable_ratio = 100 * trainable / total

    print("\ntrainable_ratio: ", trainable_ratio, "%")

    print("\nAttention weights:")

    inspect_attention_weights(model)

    # P3-3: create LoRA configuration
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

    # P3-4: attach LoRA adapters to the Base Model
    model = get_peft_model(
        model,
        lora_config
    )

    # P3-5: inspect trainable parameters after LoRA
    print("\nAfter LoRA:")

    total, trainable = count_parameters(model)

    print("\ntotal_parameters: ", total)
    print("\ntrainable_parameters: ", trainable)

    trainable_ratio = 100 * trainable / total

    print("\ntrainable_ratio: ", trainable_ratio, "%")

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
        base_dir/"outputs"/"toy_lora_adapter"
    )

    save_adapter(
        model,
        tokenizer,
        output_dir
    )
if __name__ == "__main__":
    main()
