"""Project 03: minimal LoRA fine-tuning skeleton.

不要现在运行。等 Project 03 开始时，根据硬件重新确认 base model。
"""

from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model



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
    
    # TODO P3-3: create LoraConfig
    # TODO P3-4: get_peft_model
    # TODO P3-5: inspect trainable parameters again
    # TODO P3-6: tokenize toy SFT data and write training loop / Trainer version
    print("Project 03 skeleton ready. Do not start before finishing Project 02.")


if __name__ == "__main__":
    main()
