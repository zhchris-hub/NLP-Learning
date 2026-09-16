# Project 03 — LoRA / PEFT Fine-tuning

> 当前状态：**已准备，暂不开工。先完成 Project 01 和 02。**

## 目标

理解并亲手跑通：

```text
Base Causal LM
↓
选择 target modules
↓
LoraConfig
↓
get_peft_model
↓
只训练少量 LoRA 参数
↓
保存 Adapter
↓
加载 Adapter 推理
```

## Upstream

主要参考 Hugging Face `peft` 官方仓库和 `examples/causal_language_modeling/`。

## Milestones

1. 加载一个小型 Causal LM
2. 统计全部参数 / 可训练参数
3. 配置 LoRA rank / alpha / target modules
4. 再次统计可训练参数
5. 用 toy instruction data 跑最小 SFT
6. 保存与重新加载 adapter
7. 对比 Full Fine-tuning 与 LoRA 的参数规模和显存需求

默认模型只是占位选择，开始 Project 03 时会根据你当时的本机 GPU / RAM 再确认，不要现在下载。
