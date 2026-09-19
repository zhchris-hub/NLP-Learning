# Project 01 — BERT 中文文本分类

> 状态：✅ 已完成  
> 目标：不用 Hugging Face Trainer，亲手走通一次完整的 BERT 中文文本分类训练链路。

## 1. 项目总览

这个项目解决的是一个最基础、但非常重要的 NLP 下游任务：

```text
输入中文文本
    ↓
BERT 编码
    ↓
得到句子表示
    ↓
二分类器
    ↓
类别 0 / 类别 1
```

完整数据流：

```text
CSV(text, label)
    ↓
load_examples()
    ↓
Python list[dict]
    ↓
TextClassificationDataset
    ↓
Tokenizer
    ↓
单条样本：
input_ids / attention_mask / token_type_ids  [T]
labels                                      scalar
    ↓
DataLoader
    ↓
Batch：
input_ids / attention_mask / token_type_ids  [B, T]
labels                                      [B]
    ↓
BERT
    ↓
last_hidden_state [B, T, 768]
    ↓
Pooling
    ↓
sentence representation [B, 768]
    ↓
Dropout
    ↓
Linear(768 -> 2)
    ↓
logits [B, 2]
    ↓
CrossEntropyLoss
    ↓
backward()
    ↓
optimizer.step()
```

---

## 2. 文件职责

```text
02_bert_text_classification/
├── README.md
├── requirements.txt
├── dataset.py      # CSV -> 单条 Tensor 样本
├── model.py        # BERT -> Pooling -> Linear -> logits
├── train.py        # 总入口：训练 + 每轮验证
├── evaluate.py     # Accuracy / Precision / Recall / F1
└── data/
    ├── train.csv
    └── valid.csv
```

复习时建议按这个顺序看：

```text
train.py
   ↓
dataset.py
   ↓
model.py
   ↓
evaluate.py
```

因为 `train.py` 是总指挥，另外三个文件分别完成数据、模型和评估。

---

## 3. Dataset / DataLoader

### Dataset

`load_examples()` 先把 CSV 读成普通 Python 数据：

```python
[
    {"text": "这家店很好", "label": 1},
    {"text": "体验很差", "label": 0},
]
```

`TextClassificationDataset.__getitem__()` 再完成：

```text
原始字符串
↓
tokenizer
↓
input_ids / attention_mask / token_type_ids
↓
Tensor [1, T]
↓
squeeze(0)
↓
单条样本 Tensor [T]
```

同时自己加入监督标签：

```text
labels -> LongTensor scalar
```

### DataLoader

Dataset 一次返回一条样本，DataLoader 负责组成 batch：

```text
[T]
[T]
[T]
[T]
 ↓ stack
[B, T]
```

本项目 `batch_size=4`、`max_length=64`，所以一个典型 batch 是：

```text
input_ids       [4, 64]
attention_mask  [4, 64]
token_type_ids  [4, 64]
labels          [4]
```

---

## 4. 模型结构

```text
BertClassifier
├── BertModel
├── Pooling
├── Dropout
└── Linear(768 -> 2)
```

BERT 输入：

```text
[B, T]
```

BERT 最后一层输出：

```text
last_hidden_state = [B, T, 768]
```

其中：

- `B`：batch size
- `T`：序列长度
- `768`：bert-base-chinese 的 hidden size

分类器需要一句话对应一个向量，因此要先把：

```text
[B, T, 768]
```

变成：

```text
[B, 768]
```

这一步就是 Pooling。

---

## 5. 两种 Pooling

### 5.1 CLS Pooling

```python
outputs.last_hidden_state[:, 0, :]
```

shape：

```text
[B, T, 768]
↓ 取第 0 个 token（[CLS]）
[B, 768]
```

### 5.2 Masked Mean Pooling

不能直接对 64 个位置全部求平均，因为其中有 PAD。

`attention_mask`：

```text
有效 token：1
PAD：      0
```

所以流程是：

```text
attention_mask [B, T]
↓ unsqueeze(-1)
[B, T, 1]
↓
hidden_state * mask
↓
PAD 位置清零
↓
沿 token 维求和
↓
除以有效 token 数量
↓
[B, 768]
```

两种 Pooling 最终 shape 都是 `[B, 768]`，所以后面的分类头完全一样。

---

## 6. Linear 分类头

本项目：

```python
nn.Linear(768, 2)
```

参数量：

```text
weight: 2 × 768 = 1536
bias:   2
总计:   1538
```

通用公式：

```text
Linear(in_features, out_features)

参数量
= in_features × out_features + out_features
```

Batch size 不影响参数量，因为一整个 batch 共用同一套模型参数。

---

## 7. Training Loop

整个深度学习训练核心可以压缩成五步：

```text
optimizer.zero_grad()
        ↓
forward
        ↓
loss
        ↓
loss.backward()
        ↓
optimizer.step()
```

分别表示：

1. 清除上一批残留梯度。
2. 用当前参数做前向传播。
3. 用 logits 和真实 labels 计算损失。
4. 反向传播，计算梯度。
5. optimizer 根据梯度真正更新参数。

特别注意：

```text
backward() != 更新参数
```

真正修改参数的是：

```python
optimizer.step()
```

本项目使用：

```python
torch.optim.AdamW(...)
```

---

## 8. Training / Evaluation 的区别

训练阶段：

```python
model.train()
```

并执行：

```text
forward -> loss -> backward -> optimizer.step
```

评估阶段：

```python
model.eval()

with torch.no_grad():
    ...
```

只做：

```text
forward -> prediction -> metrics
```

不做反向传播，也不更新模型。

其中：

- `model.eval()`：改变 Dropout 等模块的运行行为。
- `torch.no_grad()`：关闭梯度记录。

它们不是一回事。

---

## 9. Evaluation

模型输出：

```text
logits [B, 2]
```

通过：

```python
logits.argmax(dim=-1)
```

得到每个样本的类别预测：

```text
[B]
```

然后汇总整个验证集，计算：

- Accuracy
- Precision
- Recall
- F1

当前验证集很小，因此一个样本预测变化就会让指标大幅跳动。这里的 toy 数据主要用于验证完整工程链路，而不是做正式 benchmark。

---

## 10. 实验 1：CLS vs Mean Pooling

已经完成两种方案：

```text
CLS Pooling
vs
Masked Mean Pooling
```

这个实验真正要理解的是：

> 如何从 token-level representation `[B, T, d]` 得到 sentence-level representation `[B, d]`。

当前 toy validation 太小，不应用它判断哪一种 Pooling 普遍更强。

---

## 11. 实验 2：Freeze BERT vs Full Fine-tuning

### Freeze BERT

```python
for param in self.bert.parameters():
    param.requires_grad = False
```

BERT 仍然会执行 forward，但参数不更新。

此时 BERT 更像一个固定的 Feature Extractor。

实际观察：

```text
Trainable params: 1,538 / 102,269,186
```

只有最后的 `Linear(768 -> 2)` 在训练。

### Full Fine-tuning

```text
Trainable params: 102,269,186 / 102,269,186
```

BERT 本体和分类头一起参与训练。

---

## 12. Random Seed：实验复现意识

训练里存在很多随机来源，例如：

- Linear 随机初始化
- DataLoader 的 `shuffle=True`
- Dropout

固定 seed 的主要目的：

```text
尽量让同一次实验可以重新复现
```

而跑多个 seed 的目的：

```text
检查结果稳定性，降低偶然性
```

二者不要混淆。

---

## 13. 当前主程序配置

当前 `train.py` 保留：

```python
pooling="mean"
freeze_bert=False
```

也就是：

```text
Masked Mean Pooling
+
Full Fine-tuning
```

如果要复现实验，只需要切换：

```text
pooling="cls" / "mean"
freeze_bert=True / False
```

其他变量尽量保持一致。

---

## 14. 运行

安装依赖：

```powershell
python -m pip install -r .\02_bert_text_classification\requirements.txt
```

从仓库根目录运行：

```powershell
python .\02_bert_text_classification\train.py
```

Hugging Face 可能提示未设置 `HF_TOKEN`；对于当前学习项目，这通常只是匿名访问限额提示。

加载 `BertModel` 时出现预训练任务头相关的 `UNEXPECTED` key，在当前 `AutoModel` 使用方式下也属于预期现象。

---

## 15. 复习时只记住这一条主线

```text
CSV
↓
Dataset
↓
Tokenizer
↓
DataLoader
↓
[B, T]
↓
BERT
↓
[B, T, 768]
↓
Pooling
↓
[B, 768]
↓
Linear
↓
[B, 2] logits
↓
CrossEntropyLoss
↓
backward
↓
optimizer.step

Epoch 结束
↓
evaluate
↓
argmax
↓
Accuracy / Precision / Recall / F1
```

如果能把这条链讲清楚，这个项目最核心的内容就已经掌握了。
