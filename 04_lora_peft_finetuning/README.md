# Project 03 — LoRA / PEFT Fine-tuning

> 状态：✅ 已完成  
> 目标：从真实 Qwen 权重矩阵出发，理解并亲手跑通 **LoRA 挂载 → SFT → 反向传播 → Adapter 保存 → Adapter 重载推理**。

## 1. 最终完成的完整链路

```text
Qwen2.5-0.5B-Instruct
        ↓
检查 Base Model 参数
        ↓
找到真实 q_proj / k_proj / v_proj / o_proj
        ↓
LoraConfig
        ↓
get_peft_model()
        ↓
冻结 Base W，只训练 LoRA A/B
        ↓
Instruction / Response
        ↓
Chat Template
        ↓
input_ids / attention_mask / labels
        ↓
Prompt labels = -100
        ↓
Causal LM Loss
        ↓
backward()
        ↓
AdamW 更新 LoRA A/B
        ↓
多样本、多 Epoch SFT
        ↓
save_pretrained()
        ↓
LoRA Adapter
        ↓
重新加载 Base Qwen
        +
PeftModel.from_pretrained()
        ↓
generate()
        ↓
Answer
```

这个项目的重点不是把 0.5B 模型训练成真正可用的领域模型，而是把 LoRA / PEFT 的机制拆开看清楚。

---

## 2. 文件职责

```text
04_lora_peft_finetuning/
├── README.md
├── requirements.txt
├── train_lora.py       # LoRA 挂载、SFT、保存 Adapter
├── inference_lora.py   # 重新加载 Base + Adapter 并推理
└── outputs/
    └── toy_lora_adapter/   # 运行训练后生成
```

推荐复习顺序：

```text
README.md
↓
train_lora.py
↓
inference_lora.py
```

---

## 3. Full Fine-tuning、Freeze、LoRA

### Full Fine-tuning

```text
Base Model W
↓
requires_grad = True
↓
整个 W 都可以被 optimizer 更新
```

优点是适配能力强，代价是需要训练大量参数。

### Freeze

```text
Base Model W
↓
requires_grad = False
↓
W 仍参与 Forward，但不被 optimizer 更新
```

### LoRA

对一个原始 Linear 权重：

```text
y = Wx
```

LoRA 增加一条低秩支路：

```text
y = Wx + B(Ax)
```

数学上等价于：

```text
y = (W + BA)x
```

其中：

```text
W：Base Model 原权重，冻结

A：LoRA 小矩阵，可训练
B：LoRA 小矩阵，可训练
```

LoRA 并没有删除 Base Model，而是在原权重旁边学习一个低秩修正。

---

## 4. 为什么参数会少很多

若：

```text
W: [d, d]
```

原矩阵参数量：

```text
d²
```

LoRA rank 为 `r` 时：

```text
A: [r, d]
B: [d, r]
```

可训练参数量：

```text
2dr
```

当：

```text
r << d
```

LoRA 参数就远少于完整 W。

注意：LoRA 主要减少的是 **trainable parameters、参数梯度、optimizer state 和任务特定保存量**，并不是把 Base Model 的 Forward 计算直接消掉。

---

## 5. 真实 Qwen 权重结构

Base Model：

```text
Qwen/Qwen2.5-0.5B-Instruct
```

本项目实际检查到第 0 层 Attention：

```text
q_proj.weight  [896, 896]
k_proj.weight  [128, 896]
v_proj.weight  [128, 896]
o_proj.weight  [896, 896]
```

它们分别对应：

```text
W_Q
W_K
W_V
W_O
```

其中 `W_O` 是 Attention 的 output projection，用于重新混合 Attention 输出并映射回模型主干 hidden space。

---

## 6. 本项目的 LoRA 配置

```python
LoraConfig(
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
```

含义：

- `r=8`：LoRA 的低秩瓶颈维度。
- `lora_alpha=16`：控制 LoRA 修正分支的缩放。
- `target_modules=["q_proj", "v_proj"]`：只在 Q / V projection 上挂 LoRA。
- `lora_dropout=0.05`：LoRA 分支训练时使用 5% dropout。
- `bias="none"`：不额外训练 Base Linear bias。
- `TaskType.CAUSAL_LM`：当前任务是 Causal Language Modeling。

---

## 7. LoRA A/B 的真实 Shape

挂载 LoRA 后，第 0 层实际观察到：

### q_proj

```text
Base W_Q:
[896, 896]

lora_A:
[8, 896]

lora_B:
[896, 8]
```

因此：

```text
B @ A
[896, 8] @ [8, 896]
→ [896, 896]
```

刚好可以作为 `W_Q` 的低秩修正。

### v_proj

```text
Base W_V:
[128, 896]

lora_A:
[8, 896]

lora_B:
[128, 8]
```

因此：

```text
B @ A
[128, 8] @ [8, 896]
→ [128, 896]
```

刚好与 `W_V` shape 一致。

---

## 8. LoRA 前后的真实参数量

本项目实际运行结果：

### Before LoRA

```text
total parameters:      494,032,768
trainable parameters:  494,032,768
trainable ratio:       100%
```

### After LoRA

```text
total parameters:      494,573,440
trainable parameters:      540,672
trainable ratio:          0.1093%
```

为什么 total 反而略微增加？

因为 Base Model 没有被删除，只是被冻结，同时额外增加了 LoRA A/B。

真正发生巨大变化的是：

```text
Trainable Parameters

494,032,768
↓
540,672
```

这就是 PEFT 中 “Parameter-Efficient” 的核心。

---

## 9. 540,672 个参数是怎么来的

以每层 q_proj + v_proj 为例。

q_proj：

```text
A: 8 × 896 = 7,168
B: 896 × 8 = 7,168

合计 = 14,336
```

v_proj：

```text
A: 8 × 896 = 7,168
B: 128 × 8 = 1,024

合计 = 8,192
```

每个 Transformer Layer：

```text
14,336 + 8,192
= 22,528
```

Qwen2.5-0.5B 这里共有 24 层：

```text
22,528 × 24
= 540,672
```

与程序统计完全一致。

---

## 10. SFT 到底训练什么

SFT = Supervised Fine-Tuning。

训练样本：

```text
Instruction
+
Response
```

最终组织成：

```text
system
user
assistant + 标准答案
```

虽然是 Instruction Fine-tuning，底层仍然是 Causal Language Modeling：

```text
前面的 tokens
↓
预测下一个 token
```

LoRA 和 SFT 不是一回事：

```text
SFT
→ 决定“拿什么监督数据训练”

LoRA
→ 决定“训练时允许更新哪些参数”
```

本项目做的是：

```text
LoRA + SFT
```

---

## 11. SFT 数据结构

`prepare_training_sample()` 的数据流：

```text
instruction / response
str
↓
full_messages / prompt_messages
list[dict]
↓
apply_chat_template()
↓
full_text / prompt_text
str
↓
tokenizer()
↓
input_ids / attention_mask
Tensor [1, T]
↓
labels
Tensor [1, T]
```

其中：

```text
input_ids
→ 模型能看到哪些 token

labels
→ 哪些 token 位置参与监督 Loss
```

Prompt 部分：

```text
label = -100
```

意味着这些位置不参与 Cross Entropy Loss。

所以：

```text
System + User
→ 作为上下文输入
→ 不算监督 Loss

Assistant Response
→ 保留真实 token id
→ 参与 Loss
```

---

## 12. 最小训练闭环

一次训练 Step：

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

和普通 Fine-tuning 的机制完全一样。

区别只是：

```text
Base W
requires_grad = False

LoRA A/B
requires_grad = True
```

因此 optimizer 真正更新的是 LoRA 参数。

---

## 13. Toy SFT 实验

本项目使用 4 条 toy instruction-response：

```text
RAG
LoRA
Transformer
Embedding
```

训练 2 个 Epoch。

实际平均 Loss：

```text
Epoch 1: 3.1379
Epoch 2: 2.9410
```

四条样本的第二轮 Loss 也都比第一轮低。

这个实验只能证明训练链路和参数更新在工作，不能用来评价模型真正的微调质量。

---

## 14. Adapter 保存

训练完成后：

```python
model.save_pretrained(output_dir)
```

因为此时 `model` 是 PEFT Model，所以保存的重点是 LoRA Adapter，而不是完整 Base Qwen。

本项目实际生成：

```text
toy_lora_adapter/
├── adapter_config.json
├── adapter_model.safetensors
├── chat_template.jinja
├── README.md
├── tokenizer.json
└── tokenizer_config.json
```

其中：

```text
adapter_model.safetensors
≈ 2.17 MB
```

它主要保存训练后的 LoRA A/B 参数。

`adapter_config.json` 则记录 rank、target modules、base model 等 Adapter 配置信息。

Tokenizer 文件是因为项目额外调用了：

```python
tokenizer.save_pretrained(...)
```

它们不是 LoRA 训练参数。

---

## 15. Adapter 重载

推理阶段不依赖训练进程中的模型对象，而是重新执行：

```text
干净 Base Qwen
+
磁盘上的 Adapter
↓
PeftModel.from_pretrained()
↓
LoRA Fine-tuned Model
```

核心：

```python
base_model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME
)

model = PeftModel.from_pretrained(
    base_model,
    ADAPTER_DIR
)
```

这证明了：

> 一个 Base Model 可以配合多个小型任务 Adapter 使用，而不需要每个任务都保存一整份模型权重。

---

## 16. 推理结果应该如何理解

本项目只有：

```text
4 条 toy data
×
2 epochs
=
8 次 optimizer.step()
```

因此 Adapter 重载后虽然能够正常生成，但回答质量并不能作为正式 Fine-tuning 效果证据。

本项目实际出现过错误的 LoRA 定义，但这不意味着 Adapter 重载失败。

这个阶段验证的是：

```text
Train
✅

Save Adapter
✅

Reload Base + Adapter
✅

Generate
✅
```

而不是训练一个具有实际应用质量的模型。

---

## 17. 运行

安装依赖：

```powershell
python -m pip install -r .\04_lora_peft_finetuning\requirements.txt
```

训练并保存 Adapter：

```powershell
python .\04_lora_peft_finetuning\train_lora.py
```

重新加载 Adapter 推理：

```powershell
python .\04_lora_peft_finetuning\inference_lora.py
```

---

## 18. 最终复习主线

只要能够独立解释下面这条链，这个项目的核心就掌握了：

```text
Base Qwen
↓
找到真实 Linear 权重 W
↓
LoRA: W + BA
↓
冻结 W，只训练 A/B
↓
Trainable Params 从 100% 降到 0.1093%
↓
Instruction / Response
↓
Chat Template
↓
input_ids + labels(-100 mask)
↓
Forward
↓
Loss
↓
Backward
↓
AdamW 更新 A/B
↓
Save Adapter
↓
重新加载 Base Model
+
Adapter
↓
Inference
```
