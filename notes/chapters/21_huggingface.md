# 21｜Hugging Face：从加载资源到读懂真实 BERT 输出

[返回目录](../README.md) · [上一章](20_pytorch_engineering.md) · [下一章](22_project02_walkthrough.md)

## 1. Hub、Transformers、PyTorch 是三层

Hub 是模型、tokenizer、配置与数据等资源的托管与分享平台；Transformers 是提供模型/预处理接口的库；PyTorch 是张量、自动微分与神经网络执行基础之一。你可以在本地运行从 Hub 下载的模型，不等于每次 forward 都把输入发到在线推理服务。

`from_pretrained` 可能联网下载尚未缓存的资源，也可能读取本地目录/缓存；后面的 `model(**inputs)` 在当前代码中是本地 PyTorch 前向，而不是隐含付费 API 请求。[AutoClasses](https://huggingface.co/docs/transformers/model_doc/auto)

## 2. AutoTokenizer.from_pretrained 每块都解释

```python
model_name = 'google-bert/bert-base-chinese'
tokenizer = AutoTokenizer.from_pretrained(model_name)
```

`AutoTokenizer` 是自动选择具体 tokenizer 的工厂入口类；`from_pretrained` 是加载方法；model_name 可以是 Hub repo_id，也可以是符合要求的本地已保存目录；返回的 tokenizer 是具体可用对象，类型未必就叫 AutoTokenizer。

加载会根据配置与文件识别适合的 tokenizer。词表、规范化和特殊 token 规则被载入，不是在此训练一个新 tokenizer。缓存命中时通常无需重复下载全部文件，但仍可能进行元数据请求；离线使用需确认资源已准备好并使用相应配置。

## 3. 三种看似相似的调用，其实职责不同

| 代码 | 主要目的 | 典型返回 |
|---|---|---|
| `AutoTokenizer.from_pretrained(name)` | 加载工具对象 | 具体 tokenizer |
| `tokenizer.tokenize(text)` | 观察切分结果 | token 字符串 list |
| `tokenizer(text,return_tensors='pt')` | 构造模型输入 | BatchEncoding，值为 Tensor |

第三种写法利用对象可调用协议；第一种是类上的加载入口；第二种是显式实例方法。你之前觉得“同一个 tokenizer 有时括号、有时 tokenize，好像换了东西”，现在可以从对象接口角度统一理解。

`self.tokenizer(...)` 只是从 Dataset 对象的属性取得同一个 tokenizer 来调用。`encoding` 和 `inputs` 是接收结果的变量名，不影响结果实际类型。[Tokenizer 文档](https://huggingface.co/docs/transformers/main_classes/tokenizer)

## 4. 重现我们第一次成功的输入

```python
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained('google-bert/bert-base-chinese')
text = '我正在学习自然语言处理'
inputs = tokenizer(text, return_tensors='pt')
print(list(inputs.keys()))
print(inputs['input_ids'].shape)
print(tokenizer.convert_ids_to_tokens(inputs['input_ids'][0].tolist()))
```

在我们使用的中文 BERT tokenizer 中，正文为 11 个字符 token，加 CLS/SEP 得 13 个位置，所以 input_ids 为 `[1,13]`。`.tolist()` 将这一条 ID Tensor 转成 Python list，便于观察/与接口契约对齐，不是 embedding 操作。

实际对话中你得到的 ID 是 `[101,2769,3633,1762,2110,739,5632,4197,6427,6241,1905,4415,102]`。这些编号是当前词表事实，不要求记忆；重要的是第一维 batch=1、第二维包含特殊标记。

## 5. inputs 的字段究竟是什么

`input_ids` 是 token 编号；`token_type_ids` 是片段编号；`attention_mask` 是有效位置标记。当前单句没有 PAD，attention_mask 全 1；token types 全 0 表示同一片段，不是“全部无效”。

模型/Tokenizer 不同，字段集合可能不同。不要对所有模型都无条件索引 token_type_ids；当前 BERT 可以用，跨模型通用函数则要根据签名与配置处理。

`inputs.keys()` 返回字段名的视图，`inputs.items()` 逐对迭代字段名和值。若 KeysView 打印了很长的映射，改成 `list(inputs.keys())` 更清楚；不用由打印外观猜其语义。

## 6. AutoModel 加载的才是神经网络

```python
import torch
from transformers import AutoModel

model = AutoModel.from_pretrained('google-bert/bert-base-chinese')
model.eval()
with torch.no_grad():
    outputs = model(**inputs)
hidden = outputs.last_hidden_state
print(hidden.shape)
```

这里代码续接上段已创建的 inputs。AutoModel 加载基础模型结构及权重，不为你当前情感任务自动训练一个分类器。`model.eval` 与 no_grad 分别处理模块执行模式和梯度记录。

`**inputs` 将映射字段展开成关键字实参。若输入额外含某个 forward 不支持的字段，就可能报错；并不是只要来自 tokenizer 的任意字典都对所有模型通用。

## 7. 输出为什么不是一个 Tensor

HF 模型常返回结构化 ModelOutput，可通过属性取 `last_hidden_state`，也支持部分字典/元组式访问行为。具体字段随模型、任务头、选项而变化，不能把所有输出都理解成一个普通 dict 或统一元组。[模型输出文档](https://huggingface.co/docs/transformers/main_classes/output)

当前基础 BERT 的 last_hidden_state 为 `[1,13,768]`。取 `hidden[0]` 得一句的 `[13,768]`；取 `hidden[:,0,:]` 得 batch 中所有 CLS 的 `[1,768]`；取 `hidden[0,1,:]` 得第一个正文“我”的 `[768]`。

这个 hidden 已通过多层 Transformer，不能再叫“刚查表出来的原始 embedding”。单词表 lookup 与上下文化网络输出的区别，是我们整个学习路线的主线之一。

## 8. config 是架构说明，不是当前 batch 数据

`model.config.hidden_size` 读取隐藏宽度，当前检查点是 768；也能看到层数、头数、词表大小等配置。config 的架构参数与实际训练权重是不同文件/对象角色，单有 config 不代表已有预训练权重。

`AutoModel.from_config(config)` 一般按配置创建模型，通常不是加载训练好的权重；`from_pretrained` 才会按资源加载对应参数。不要只因为模型名称相似就把两个接口等同。[AutoModel 文档](https://huggingface.co/docs/transformers/model_doc/auto) / [当前检查点配置](https://huggingface.co/google-bert/bert-base-chinese/blob/main/config.json)

## 9. 为什么加载日志里有 UNEXPECTED

你实际运行基础 `BertModel` 时看到 `cls.predictions...`、`cls.seq_relationship...` 等 UNEXPECTED。一个包含预训练任务头的检查点，被加载成不带这些头的基础模型时，检查点里的多余头权重可能不会使用。

这在“有意换架构/任务头”的情境可解释，但**不能将所有 UNEXPECTED/MISSING 都一律忽略**。需要核对哪些 key、多余还是缺失、是否本来就预期完全同构。若新加 `nn.Linear(768,2)`，它是当前代码随机初始化的新分类头，并不因为 BERT 已预训练就也训练好了。

这段解释针对你贴出的具体 key 与基础模型选择；不是对所有加载警告的通用豁免。

## 10. 环境与下载问题按层诊断

你已在 Windows 的 `.venv` 环境成功 import 并跑过 tokenizer/BERT 热身。venv 是 Python 包隔离环境，不是另一个完整操作系统，也不等于重新训练模型。默认新建 venv 不会自动继承全局安装的所有包；是否重复下载安装取决于包缓存与安装方式。[venv 官方文档](https://docs.python.org/3.13/library/venv.html)

读错误可以按层分类：ModuleNotFoundError 检查当前解释器/依赖；RepositoryNotFoundError 先核对 repo_id 与访问条件；形状错误核对输入协议；设备不一致检查 `.device`；CUDA 内存不足再检查模型与 batch/长度等资源需求。

你遇到过把 google 拼成 geogle，这时通用 401 提示不代表必须申请私有仓库权限。公开资源也可能有匿名请求限制；先按实际错误定位，不要把密钥贴到聊天或提交进 Git。此笔记不要求改动你已经工作的 Python 版本。

## 11. 一个类型追踪表

| 变量 | 类型角色 | shape/结构 | 下一位使用者 |
|---|---|---|---|
| text | str | 原始文本 | tokenizer |
| tokenizer | 具体 tokenizer 对象 | 词表/规则接口 | 编码文本 |
| inputs | BatchEncoding | key→Tensor | model kwargs |
| input_ids | integer Tensor | `[B,T]` | embedding lookup |
| outputs | ModelOutput 类对象 | 含 last_hidden_state 等 | 任务代码 |
| hidden | float Tensor | `[B,T,d]` | pooling / 任务头 |
| cls_vector | float Tensor | `[B,d]` | Linear |

这张表比背 API 名称更重要。以后每遇到新函数，先补上“类型、shape、用途、下一位调用者”。

## 12. 自测与答案

**题 1**：from_pretrained 加载 tokenizer 是否也把 BERT 权重全部加载了？

**答**：不是。Tokenizer 与模型的加载职责分开；AutoModel 加载网络权重。

**题 2**：`tokenizer(text)` 为什么不用 `.tokenize` 也能分词？

**答**：它是更完整的可调用编码入口，包含 tokenization、ID 映射与输入格式准备，而不仅是查看 token 字符串。

**题 3**：`[1,13,768]` 中 768 是否表示 768 个候选答案？

**答**：不是，它是每个位置的隐藏特征宽度。候选类别数/词表大小出现在后续输出头的最后一维。

**题 4**：热身 BERT forward 成功，是否就完成了中文分类训练？

**答**：没有。尚需任务头、带标签数据、优化过程与验证。能算 hidden 只是运行链的一部分。
