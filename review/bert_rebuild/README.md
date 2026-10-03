# BERT 闭卷重建 · 第一关：Dataset / DataLoader

**状态：练习骨架已就绪，三个方法等待你亲手实现。**

这里是独立复习区，不覆盖 `02_bert_text_classification/` 的已完成代码。
这一关只练“单条样本怎样变成 Tensor，再怎样组成 batch”，不加载 BERT 模型、不训练、不新增 MoE 或 Capstone 功能。

## 先做什么

打开 `dataset.py`，依次完成 `TextClassificationDataset` 的三个方法：

| 方法 | 本关需要你实现的职责 |
|---|---|
| `__init__` | 保存后面取样本需要的信息 |
| `__len__` | 返回样本数量 |
| `__getitem__` | 取一条文本与标签，编码并返回 Tensor 字典式结构 |

每个方法上面都有输入、输出或处理顺序提示，没有完整参考实现。
实现完成后删除对应的 `raise NotImplementedError(...)`。

`check_data.py` 已经写好，只负责验收。不要先修改检查脚本让错误结果通过。

## 目录

```text
review/bert_rebuild/
├── README.md          # 任务、接口、运行方式
├── requirements.txt   # 本关依赖
├── dataset.py         # 你填写三个 TODO
└── check_data.py      # 已写好的检查入口
```

暂时不创建 `model.py / train.py / evaluate.py`。第一关通过后再往后加。

## 输入输出约定

原始数据是 `list[dict]`，一条样本例如：

```python
{"text": "这家店的服务非常好以后还会再来", "label": 1}
```

检查脚本的四条样本取自原仓库 `02_bert_text_classification/data/train.csv`，标签顺序是 `[1, 1, 0, 0]`。这次暂时不需要写 CSV 读取函数。

使用 `google-bert/bert-base-chinese` 的 tokenizer，`max_length=64`。
单条返回可以是普通字典，也可以是 tokenizer 的 `BatchEncoding`，但必须提供下列字段：

| 字段 | 单条样本 shape | 4 条组成 batch 后的 shape | dtype |
|---|---|---|---|
| `input_ids` | `[64]` | `[4, 64]` | `torch.long` |
| `attention_mask` | `[64]` | `[4, 64]` | `torch.long` |
| `token_type_ids` | `[64]` | `[4, 64]` | `torch.long` |
| `labels` | `[]`，标量 | `[4]` | `torch.long` |

这次是**文本二分类**：一句话一个整数标签，不使用 LoRA SFT 的逐 token 标签或 `-100` 掩码。

## API 小抄（忘记拼写可以查，不需要背整份代码）

- `truncation=True`：超出最大长度时截断。
- `padding="max_length"`：不足最大长度时补齐；这里不要仅用 `padding=True`。
- `max_length`：使用你在对象中保存的长度配置。
- `return_tensors="pt"`：返回 PyTorch Tensor，注意 `tensors` 末尾的 `s`。

形状目标：

```text
原始一条文本
    ↓ tokenizer
[1, 64]
    ↓ Dataset 整理单条形状
[64]
    ↓ DataLoader 组合四条
[4, 64]
```

提示只给到这里。先尝试自己写，卡住时在代码中注明“知道要做什么，但忘记哪一行怎么写”。

## 运行

在已有的 `.venv` 中，从 `NLP-Learning` 仓库根目录执行。
如果当前环境已经能运行原 BERT 项目，不必重复安装；缺依赖时执行：

```powershell
python -m pip install -r .\review\bert_rebuild\requirements.txt
```

补全 Dataset 后运行：

```powershell
python .\review\bert_rebuild\check_data.py
```

首次运行尚未补全的骨架，会在对应方法处抛出带有中文 TODO 说明的 `NotImplementedError`。这是留给你实现的位置，不代表环境坏了。首次获取 tokenizer 文件可能需要联网；脚本不会加载 BERT 模型权重。

检查内容：样本数、BERT 输入字段、Tensor 类型、单条与 batch 的 shape、整数 dtype、每条标签和 batch 标签顺序。这是第一关的接口检查，不是完整的分词语义或训练效果测试。

成功时末尾会出现：

```text
batch labels: tensor([1, 1, 0, 0])
PASS：本关的数量、字段、shape、dtype 与标签检查通过。
```

运行时不要加 `python -O`，否则 Python 会关闭脚本里的 `assert` 检查。

## 这次复习怎样算完成

先自行完成三个方法，再运行检查，最后解释清楚为什么单条输入是 `[64]`、batch 是 `[4, 64]`，而分类标签是标量 / `[4]`。

当前项目整体回顾路线：

```text
Dataset / DataLoader（当前）
    ↓
BERT -> Pooling -> Linear
    ↓
训练循环 -> 验证
```

不要求一次默写完整项目。第一关通过后再进入下一关。

## 官方接口参考

仅用于核对 API，不提供本练习的完整答案。

- [PyTorch Dataset / DataLoader](https://docs.pytorch.org/tutorials/beginner/basics/data_tutorial.html)
- [Transformers Tokenizer 参数](https://huggingface.co/docs/transformers/main_classes/tokenizer)

本练习沿用原项目的数据格式和 Dataset 接口；检查脚本是为这次重建新增的工具。
