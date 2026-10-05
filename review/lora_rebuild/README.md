# LoRA / PEFT 闭卷重建

这次不再拆很多小关，只做三大块：

```text
① Base Qwen -> Attach LoRA
② SFT Data -> Train
③ Save Adapter -> Reload -> Inference
```

目标不是重新学一遍，而是快速把之前已经跑通的 LoRA 主线重新写回来。

## 目录

```text
review/lora_rebuild/
├── README.md
├── requirements.txt
├── attach_lora.py
├── check_attach.py
├── train_lora.py
├── check_training.py
├── inference_lora.py
└── check_reload.py
```

---

## 第一块：Attach LoRA

核心：

```text
Base Qwen
↓
检查总参数 / 可训练参数
↓
LoraConfig
↓
get_peft_model
↓
Base W 冻结
LoRA A/B 可训练
```

本次配置继续沿用原项目：

```text
model:
Qwen/Qwen2.5-0.5B-Instruct

r = 8
lora_alpha = 16
target_modules = ["q_proj", "v_proj"]
lora_dropout = 0.05
task_type = CAUSAL_LM
```

重点 Shape：

```text
q_proj:
A [8, 896]
B [896, 8]

v_proj:
A [8, 896]
B [128, 8]
```

记住：

```text
W 原参数
→ 冻结

A / B
→ 新增 LoRA 参数
→ 训练
```

运行：

```powershell
python .\review\lora_rebuild\check_attach.py
```

---

## 第二块：SFT + Train

训练数据：

```text
instruction + response
↓
full_messages:
system + user + assistant正确答案

prompt_messages:
system + user
```

然后：

```text
full_text
↓ tokenizer
input_ids [1,T]

prompt_text
↓ tokenizer
prompt_length
```

构造：

```text
labels = input_ids.clone()

Prompt 部分：
labels = -100

Assistant Response：
保留真实 token id
```

也就是：

> Prompt 作为上下文输入，但不参与监督 Loss；只监督 Assistant Response。

训练：

```text
optimizer.zero_grad()
↓
model(...)
↓
outputs.loss
↓
loss.backward()
↓
optimizer.step()
```

运行：

```powershell
python .\review\lora_rebuild\check_training.py
```

这个检查主要使用 Toy Model / Toy Tokenizer，所以可以快速验证训练逻辑。

---

## 第三块：Adapter 保存 / 重载 / 推理

训练完成后：

```text
PEFT Model
↓
save_pretrained()
↓
adapter_model.safetensors
adapter_config.json
```

核心概念：

```text
不会重新保存一整份 Base Qwen

而是：

Base Qwen
+
小型 LoRA Adapter
```

重载：

```text
干净 Base Qwen
↓
PeftModel.from_pretrained(
    base_model,
    adapter_dir
)
↓
恢复 LoRA 模型
```

推理：

```text
question
↓
messages
↓
Chat Template
↓
Tokenizer
↓
model.generate()
↓
切掉 Prompt tokens
↓
decode()
↓
answer
```

运行快速检查：

```powershell
python .\review\lora_rebuild\check_reload.py
```

真实训练完成并保存 Adapter 后，再运行：

```powershell
python .\review\lora_rebuild\inference_lora.py
```

---

## 这次复习真正要记住的主线

```text
Base Qwen
↓
LoRA: W + BA
↓
只训练 A / B
↓
Instruction SFT
↓
labels Prompt = -100
↓
Forward
↓
Loss
↓
Backward
↓
AdamW
↓
Save Adapter
↓
重新加载 Base + Adapter
↓
Generate
```

如果这条链能独立讲清楚，LoRA 这次重建就完成。
