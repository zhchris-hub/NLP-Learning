# 22｜把理论接回仓库：Dataset → DataLoader → BERT 分类头

[返回目录](../README.md) · [上一章](21_huggingface.md) · [下一章](23_end_to_end_review.md)

> 本章讲的是仓库目录 `02_bert_text_classification`，也就是我们口中的 Project 01。目录编号 02 是因为 01 已用于 HF 热身。源码核对基于提交 `3014658b375ff05cfe714b318145e7ccf1033372`；它不是对未来 main 版本的自动追踪。原源码保持不动，下面展示的是学习用注释与接口说明。

## 1. 先看文件职责，不急着填 TODO

| 文件/对象 | 接收 | 返回/作用 | 谁使用它 |
|---|---|---|---|
| CSV | 文本与类别标注 | text,label 两列 | load_examples |
| load_examples | CSV 路径 | `list[dict]` | Dataset 构造函数 |
| TextClassificationDataset | 样本列表、tokenizer、长度 | 支持索引取一条编码样本 | DataLoader |
| DataLoader | Dataset、batch 配置 | 一批字段 Tensor | train.py |
| BertClassifier | 输入字段 | logits `[B,C]` | 训练/验证逻辑 |
| evaluate.py | 模型与验证集 | 指标（当前待实现） | 后续训练流程 |

“这个函数需要返回什么”由上下游合同决定，不是靠名字猜。Dataset 没有为所有任务统一规定只能返回某一种 dict，我们项目选择这种形式，是为了按字段堆叠并显式分离输入与标签。[PyTorch 数据接口](https://docs.pytorch.org/docs/stable/data.html)

## 2. CSV → Python 样本列表

对应[仓库 dataset.py](../../02_bert_text_classification/dataset.py)：

```python
def load_examples(csv_path: str | Path) -> list[dict]:
    examples = []
    with open(csv_path, 'r', encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            examples.append({'text':row['text'], 'label':int(row['label'])})
    return examples
```

这是函数节选，需要文件顶部已有 csv、Path 导入。csv_path 是要打开的路径；`'r'` 是只读；`utf-8-sig` 可处理 UTF-8 文件开头的 BOM；`newline=''` 让 csv 模块按其规则处理换行。DictReader 用表头作 key，读入的 label 默认是文本，因此 int 转成整数。[CSV 文档](https://docs.python.org/3.13/library/csv.html)

结果如 `[{"text":"这家店很好","label":1}, ...]`，仍是普通 Python 数据，不是 Tensor，不是 BERT 输出。当前自带 20 条训练/6 条验证文本是教学烟雾测试小样本，**不是可信基准数据，不应用它们的分数宣称模型泛化能力**。

## 3. Dataset 初始化不是提前编码所有文本

```python
class TextClassificationDataset(Dataset):
    def __init__(self, examples, tokenizer, max_length: int=64):
        self.examples = examples
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.examples)
```

当前初始化只保存三个对象/值；真正编码发生在索引取样时。因此 `len(dataset)` 可以工作，而尚未实现 getitem 时 `dataset[0]` 才会命中 TODO。self.tokenizer 是存进去的同一个 tokenizer，不是另一个分词算法。

max_length=64 是我们的教学配置，并非 BERT 所有使用场景的固定长度。当前固定 padding 策略把每条最终输入长度控制为 T=64；后续动态 padding 会改变这个策略，但不改变“Dataset/Collator 提供模型所需输入”的合同思想。

## 4. `__getitem__` 完整的逐步读法

以下对应你已经提交的核心逻辑，作为类内方法阅读：

```python
def __getitem__(self, index):
    example = self.examples[index]     # dict: 一条原始样本
    text = example['text']             # str: 原始句子
    label = example['label']           # int: 当前句子的类别

    encoding = self.tokenizer(
        text,                         # 要编码的文本
        truncation=True,              # 太长允许截断
        padding='max_length',         # 太短补 PAD
        max_length=self.max_length,   # 最终长度限制，含特殊 token
        return_tensors='pt',          # value 返回 PyTorch Tensor
    )

    for key, value in encoding.items():
        encoding[key] = value.squeeze(0)  # [1,T] → [T]

    encoding['labels'] = torch.tensor(label, dtype=torch.long)
    return encoding
```

这不是返回某个预测标签，而是返回**已知训练样本的输入+真实标签**。标签来自 CSV，不是 tokenizer 推测出来。`encoding` 是类字典对象；它包含若干 Tensor，但不能说整个 encoding 自己是一个 `[1,T]` Tensor。

## 5. 为什么挤掉的是 1，而不是丢一条数据

Tokenizer 单次处理一句并返回 Tensor，输入字段为 `[1,T]`。Dataset 的每次 getitem 负责一条样本，我们将这个临时 batch 轴去掉，字段变 `[T]`。随后 DataLoader 会把 B 条 `[T]` stack 成 `[B,T]`。

```text
单次 tokenizer： [1,64]
getitem 返回：   [64]
4 条样本堆叠：  [4,64]
```

若不去掉，会变 `[4,1,64]`。这里使用 squeeze(0) 的前提是每次只编码一条样本；它不是任意 `[B,T]` 到 `[T]` 的降维算法。labels 用标量 Tensor `[]`，四个堆叠成 `[4]`，不是 `[4,64]`，因为每句只有一个情感类别。

## 6. labels 的 s 是接口约定，不是 Python 魔法

原始样本 key 叫 label，编码样本 key 约定叫 labels。你最初少写 s，本身仍能创建一个合法字典，但后续 `batch['labels']` 会找不到它。错误在上下游约定不一致，而不在 label 这个名字是语法禁用。

类别编号形式的 CrossEntropyLoss 要求目标为 long；`torch.tensor(label,dtype=torch.long)` 明确表示一个整数类别。Tokenizer 对输入正文作转换，不会知道“这句是正面”，因此由 Dataset 加入监督字段。

## 7. train.py 如何让整个流程开始

对应[仓库 train.py](../../02_bert_text_classification/train.py)：

```python
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
train_examples = load_examples(TRAIN_PATH)
train_dataset = TextClassificationDataset(train_examples,tokenizer,max_length=64)
train_dataloader = DataLoader(train_dataset,batch_size=4,shuffle=True)
batch = next(iter(train_dataloader))
```

这段假定 imports 和 MODEL_NAME/TRAIN_PATH 已按文件定义。DataLoader 的第一个参数是数据源；batch_size 是每批上限；shuffle 是打乱样本索引。`iter` 创建遍历状态，`next` 只取当前第一批，不是完成了整个 epoch。

你的真实运行输出确认：input_ids/token_type_ids/attention_mask 都是 `[4,64]`，labels 是 `[4]`。这验证了第一批的数据接口，不等于所有异常样本、训练/验证/模型都已测试完。

## 8. 可读打印比巨大的 KeysView 更有用

```python
print('fields:', list(batch.keys()))
for name, value in batch.items():
    print(name, value.shape, value.dtype)
print('labels:', batch['labels'])
```

inputs 与 batch 可能是映射子类；打印 keys 视图时某些表示会连带显示值。我们只想字段名，所以转换成 list。`for key,value` 是解包，name 是字符串，value 是 Tensor，`.shape` 是属性，不调用 shape()。

`shuffle=True` 时某一批标签可能都是同一类，也可能混合；不要从一批 `[0,1,1,0]` 推断数据永远按这种模式分布。

## 9. model.py：你已经写出的模型是什么

对应[仓库 model.py](../../02_bert_text_classification/model.py)：

```text
BertClassifier (nn.Module)
├─ bert: AutoModel 加载的预训练 BERT
├─ dropout: 新建 Dropout
└─ classifier: 新建 Linear(hidden_size,num_labels)
```

初始化只搭建并加载部件；forward 指定如何使用它们。`self.bert.config.hidden_size` 从模型配置读宽度，避免写死 768。新建分类 Linear 尚未经历情感训练，不能把“BERT 是预训练模型”推成“分类头也已经懂正负面”。

## 10. 分类 forward 的 shape 合同

```python
def forward(self,input_ids,attention_mask,token_type_ids=None):
    outputs = self.bert(
        input_ids=input_ids,
        attention_mask=attention_mask,
        token_type_ids=token_type_ids,
    )
    cls_vector = outputs.last_hidden_state[:,0,:]
    cls_vector = self.dropout(cls_vector)
    logits = self.classifier(cls_vector)
    return logits
```

| 步骤 | shape | 说明 |
|---|---|---|
| IDs/mask | `[B,T]` | 编号与读取控制 |
| BERT hidden | `[B,T,768]` | 每位置上下文化表示 |
| raw CLS | `[B,768]` | 第 0 位置用于句子任务 |
| Dropout | `[B,768]` | 模式相关的随机正则化 |
| Linear | `[B,2]` | 每句两个类别分数 |

Batch 行向量形式是 $Z=UW^\top+b$，其中 $U:[B,768],W:[2,768]$。不要写 $WU$ 后再套这些 shape。CLS 是这里的 pooling 选择，raw CLS 与 BERT pooler_output 不能直接当同一实现。

## 11. 为什么这个 model 不能直接接 `**batch`

Batch 含 labels，而当前 forward 没这个形参。把它全部展开会报 unexpected keyword argument。当前学习测试应显式传：

```python
model.eval()
with torch.no_grad():
    logits = model(
        input_ids=batch['input_ids'],
        attention_mask=batch['attention_mask'],
        token_type_ids=batch.get('token_type_ids'),
    )
print(logits.shape)
```

这是**接下来进行单批模型测试的参考代码**，不是说仓库 train.py 目前已经加入它。`.get` 在 key 不存在时返回 None，当前 BERT 支持这个默认；更通用模型仍需核对签名。后面算 loss 时单独取 batch['labels']。

## 12. 数据返回值为后面的损失服务

```mermaid
flowchart TD
    CSV[CSV: text 与 label] --> DS[Dataset getitem]
    DS --> DL[DataLoader 按字段 stack]
    DL --> X[输入字段 B,T]
    DL --> Y[真实 labels B]
    X --> M[BertClassifier]
    M --> Z[logits B,2]
    Z --> LOSS[CrossEntropyLoss]
    Y --> LOSS
    LOSS --> BW[backward 求梯度]
    BW --> STEP[optimizer step 更新]
```

图最后的训练连接是总体目标；当前仓库训练循环还待实现。它解释为何 getitem 必须带着标签返回：虽然 labels 不参与当前自定义模型的 forward，但后面监督训练需要它。

## 13. 训练与验证还缺哪些内容

接下来应明确 device、optimizer、criterion、epoch/batch 循环、训练/验证模式切换、验证集统计、保存与恢复、错误分析。基础训练顺序是 zero_grad→forward→loss→backward→step。验证不更新参数。

评价指标不要只看 accuracy：类别不均衡时需 precision/recall/F1，明确正类与 macro/micro 等平均方式。数值分母为零要按协议处理。验证集用于模型选择，测试集最后做独立评估，不要反复用测试集调参。

最小样本是否能过拟合是排错工具，真实外部分布表现才涉及泛化。当前 toy CSV 的存在主要为跑通管线，不应当作简历上的高性能结论。完整指标与实验将在真正学习到时再增加实践记录，不在本章凭空补出成绩。

## 14. 接手工程时的一套固定路线

先读 README 的任务与接口→入口脚本看对象怎么创建→数据层看一条样本→模型看 forward 与 shape→损失看谁是监督→最后看循环与存储。每次只追一个具体问题。

遇到语法不懂，先把变量写成“类型、shape、来源、下一位消费者”的四列表。你已经发现“先给我看清全链路，再让我写”更合适，因此笔记的完整代码是读代码材料，不是要求你一次默写所有细节。

## 15. 自测与答案

**题 1**：getitem 已返回标签，模型是不是训练结束了？

**答**：不是，只是准备了训练数据。参数更新必须由后续计算损失、反向传播和优化器执行。

**题 2**：如果 labels 返回 `[1]` 而非标量，batch 会怎样？

**答**：默认 stack 后是 `[B,1]`；当前类别编号损失通常希望 `[B]`，需按明确合同构造。

**题 3**：forward 的输出是不是 `outputs.last_hidden_state`？

**答**：内部 BERT 返回结构化 outputs，外部 BertClassifier 最终返回的是经过 CLS/Dropout/Linear 的 logits Tensor。两个模型的输出层次不同。

**题 4**：目前可以宣称 Project 01 已完成吗？

**答**：不能。源码已实现 Dataset、DataLoader 检查与分类 forward；完整训练、验证与实验仍待完成，单批分类 forward 的实际运行也应根据后续日志确认。
