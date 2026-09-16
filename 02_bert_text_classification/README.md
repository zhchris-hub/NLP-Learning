# Project 01 — BERT 中文文本分类

## 目标

做一个真正完整、可解释的中文二分类系统：

```text
CSV text,label
    ↓
Dataset
    ↓
DataLoader
    ↓
Tokenizer
    ↓
input_ids / attention_mask
    ↓
BERT
    ↓
Pooling
    ↓
Linear Classifier
    ↓
logits
    ↓
CrossEntropyLoss
    ↓
backward / optimizer.step
```

第一版**不用 Hugging Face Trainer**，训练循环自己写。

## Upstream

主要参考 Hugging Face Transformers 官方：
`examples/pytorch/text-classification/`

我们只抽核心链路，不直接复制官方工业化脚本。

## 文件

```text
02_bert_text_classification/
├── README.md
├── requirements.txt
├── dataset.py
├── model.py
├── train.py
├── evaluate.py
└── data/
    ├── train.csv
    └── valid.csv
```

## 你的实现顺序

### Milestone 1 — Dataset

先只打开 `dataset.py`。

实现：

```python
TextClassificationDataset.__getitem__
```

要求它返回一个字典，至少包含：

```text
input_ids      shape [T]
attention_mask shape [T]
labels         scalar
```

如果 tokenizer 返回 `token_type_ids`，也保留它。

完成后，在 `train.py` 里先只拿一个 batch，打印每个字段的 key / type / shape。

### Milestone 2 — Model

实现 `model.py` 中的 `forward()`：

```text
batch
↓
BERT
↓
last_hidden_state
↓
取 [CLS] 表示
↓
Dropout
↓
Linear
↓
logits [B, num_labels]
```

### Milestone 3 — Training Loop

自己写：

```text
model.train()
for batch in loader
zero_grad
forward
loss
backward
optimizer.step
```

### Milestone 4 — Evaluation

完成 Accuracy / Precision / Recall / F1。

### Milestone 5 — 两个实验

1. `[CLS]` pooling vs Mean Pooling
2. Freeze BERT vs Full Fine-tuning

## 第一件事

现在不要碰 `model.py` 和 `train.py` 的训练逻辑。

**先实现 `dataset.py` 的第一个 TODO。**
