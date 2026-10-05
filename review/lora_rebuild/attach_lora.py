"""LoRA 重建 · 第一块：给 Base Qwen 挂 LoRA。

这一文件只负责：
1. 统计参数；
2. 创建 LoRA 配置；
3. 把 LoRA 挂到 q_proj / v_proj。

暂时不训练。
"""

from peft import (
    LoraConfig,
    TaskType,
    get_peft_model,
)


MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"


def count_parameters(model):
    """返回 (total_parameters, trainable_parameters)。"""

    # TODO 1：
    # 遍历 model.parameters()
    # 累计所有 parameter.numel()
    #
    # 如果 parameter.requires_grad == True，
    # 再累计 trainable。
    #
    # return total, trainable

    raise NotImplementedError(
        "TODO：统计总参数与可训练参数。"
    )


def build_lora_config():
    """创建并返回本次复习使用的 LoraConfig。"""

    # TODO 2：
    # 创建 LoraConfig：
    #
    # r = 8
    # lora_alpha = 16
    # target_modules = ["q_proj", "v_proj"]
    # lora_dropout = 0.05
    # bias = "none"
    # task_type = TaskType.CAUSAL_LM
    #
    # return config

    raise NotImplementedError(
        "TODO：创建 LoraConfig。"
    )


def attach_lora(base_model):
    """把 LoRA Adapter 挂到 Base Model 上并返回 PEFT Model。"""

    # TODO 3：
    # config = build_lora_config()
    #
    # TODO 4：
    # model = get_peft_model(
    #     base_model,
    #     config,
    # )
    #
    # TODO 5：
    # return model

    raise NotImplementedError(
        "TODO：把 LoRA 挂到 Base Model。"
    )
