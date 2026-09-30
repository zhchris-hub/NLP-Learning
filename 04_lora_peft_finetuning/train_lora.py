"""Project 03: minimal LoRA fine-tuning skeleton.
"""

from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model, TaskType



MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

def count_parameters(model):
    total = 0
    trainable = 0

    for parameter in model.parameters():

        parameter_count = parameter.numel()

        total += parameter_count

        if parameter.requires_grad:
            trainable += parameter_count

    return total, trainable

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
                print("shape:",parameter.shape)
                print("numel:",parameter.numel())
                print("requires_grad:",parameter.requires_grad)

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

    full_text = tokenizer.apply_chat_template(
        full_messages,
        tokenize=False,
        add_generation_prompt=False
    )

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
        return_tensor="pt",
        add_special_tokens=False
    )

    prompt_inputs = tokenizer(
        prompt_text,
        return_tensor="pt",
        add_special_tokens=False
    )

    labels = full_inputs["input_ids"].clone()

    prompt_length = prompt_inputs["input_ids"].shape[1]

    labels[:, :prompt_length] = -100

    return full_inputs, labels


def main():
    # TODO P3-1: load tokenizer and base model
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME
    )

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME
    )

    # TODO P3-2: inspect original trainable parameters
    print("\nBefore LoRA:")

    total, trainable = count_parameters(model)

    print("\ntotal_parameters: ", total)
    print("\ntrainable_parameters: ", trainable)

    trainable_ratio = 100 * trainable / total

    print("\ntrainable_ratio: ", trainable_ratio, "%")

    print("\nAttention weights:")

    inspect_attention_weights(model)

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

    print("\ntotal_parameters: ", total)
    print("\ntrainable_parameters: ", trainable)

    trainable_ratio = 100 * trainable / total

    print("\ntrainable_ratio: ", trainable_ratio, "%")

    inspect_lora_weights(model)

    print("\nBase weights after LoRA:")

    inspect_base_weights_after_lora(model)

    instruction = "请用一句话解释什么是RAG。"

    response = (
        "RAG通过检索外部资料并将其作为上下文，"
        "帮助生成模型回答问题。"
    )

    inputs, labels = prepare_training_sample(
        tokenizer,
        instruction,
        response
    )    

    print("\nTraining sample:")

    print("input_ids shape:", inputs["input_ids"].shape)
    print("attention_mask shape:", inputs["attention_mask"].shape)
    print("labels shape:", labels.shape)

    print(
        "number of supervised tokens:",
        (labels != -100).sum().item()
    )
    
    # TODO P3-3: create LoraConfig
    # TODO P3-4: get_peft_model
    # TODO P3-5: inspect trainable parameters again
    # TODO P3-6: tokenize toy SFT data and write training loop / Trainer version



if __name__ == "__main__":
    main()
