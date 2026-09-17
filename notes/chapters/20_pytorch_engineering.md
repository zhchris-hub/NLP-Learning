# 20｜PyTorch 工程桥梁：Tensor、Module、Batch 与自动微分

[返回目录](../README.md) · [上一章](19_python_reading.md) · [下一章](21_huggingface.md)

## 1. 读一个 Tensor，至少同时看四件事

```python
print(x.shape)        # 有几个轴，各轴多大
print(x.dtype)        # 元素的数据类型
print(x.device)       # CPU、CUDA 等位置
print(x.requires_grad)  # 是否需要对它跟踪梯度
```

同样 shape 的张量可以有不同用途。`input_ids:[4,64]` 通常是整数索引，不能把它强行当浮点语义特征；`attention_mask:[4,64]` 用来约束可见性，数值 1 不表示 token ID 1；隐藏状态 `[4,64,768]` 则是浮点表示。

`tensor(1)` 是零维 Tensor，shape 为 `[]`；`tensor([1])` 是一维，shape 为 `[1]`。它们都只有一个元素，但轴结构不同。将 B 个标量 stack 得 `[B]`，将 B 个 `[1]` stack 得 `[B,1]`，这会影响标签与 loss 的接口。

## 2. squeeze、unsqueeze、reshape、transpose 做的是不同事

`squeeze(0)` 只在第 0 轴长度是 1 时移除该轴；若 `[B,T]` 中 B=4，就不会把四条样本神奇压成一条。`x[0]` 则直接选第一条，会丢弃其他样本的选择范围。二者只在特定 singleton 条件下有相似结果。[squeeze 文档](https://docs.pytorch.org/docs/stable/generated/torch.squeeze.html)

`unsqueeze(dim)` 新增一个长度为 1 的轴。`reshape` 改变元素组织的形状，元素总数必须匹配（可用一个 -1 推断），但不负责解释语义。`transpose`/`permute` 交换轴，可能得到不连续的视图；view 对布局有条件，reshape 在必要时可以复制。

```python
import torch
x = torch.arange(6).reshape(1,2,3)
print(x.squeeze(0).shape)       # [2,3]
print(x.transpose(1,2).shape)   # [1,3,2]
print(x.reshape(1,6).shape)     # [1,6]
```

“维度少一个”不是所有情况都可以叫同一种降维：squeeze 移除冗余轴，平均池化聚合信息，Linear 改特征宽度，PCA 又是另一种算法。

## 3. stack 与 cat：DataLoader 为什么添一个 batch 轴

`torch.stack([a,b],dim=0)` 要求可对应的 shape 相同，新增一轴；两条 `[64]` 得 `[2,64]`。`torch.cat([a,b],dim=0)` 沿现有轴连接，两条 `[64]` 得 `[128]`。

因此不能把 DataLoader 的默认堆叠简单改成 cat，否则句子边界与 batch 轴可能被丢掉。对映射样本，默认 collate 会按同名 key 递归整理，Tensor 通常 stack；具体返回容器可能保留映射子类，不一定永远是原生 dict。[DataLoader/默认 collate](https://docs.pytorch.org/docs/stable/data.html)

Dataset 可以返回 tuple、映射或其他合适类型，不强制必须返回我们这个字典。我们选择映射，是为了字段语义清楚，并能与模型关键字参数对齐。

## 4. Dataset 是索引协议，DataLoader 是批量遍历工具

常用 map-style Dataset 提供 `__getitem__`，并通常提供 `__len__` 供采样器使用。继承 `Dataset` 是清晰规范的写法；更本质是遵守相应协议，不是“只要没继承 DataLoader 就完全不认识”。另有 IterableDataset，不能把所有数据源都想成有固定整数索引的表。

DataLoader 选择索引、取样本并批量整理。`batch_size=4` 通常每批四条，但最后一批可能较小；`drop_last=True` 才会丢掉不满批。`shuffle=True` 打乱索引顺序，不把 text 与 label 分开打乱；两者一起由同一个样本返回。

Windows 初次调试建议显式使用 `num_workers=0`，方便直接看到异常并避免多进程启动细节。它不是最优性能结论；理解管线后再按环境测试 worker 数。main guard 在 Windows 多进程场景尤其值得保留。

## 5. nn.Module 管理子层与参数

```python
import torch.nn as nn

class SmallClassifier(nn.Module):
    def __init__(self, width=3, classes=2):
        super().__init__()
        self.linear = nn.Linear(width,classes)

    def forward(self,x):
        return self.linear(x)
```

把 Linear 赋给 Module 属性会注册子模块，`model.parameters()` 可遍历相关参数，`model.to(device)` 可移动注册的参数/buffer，`model.train()/eval()` 会递归影响子模块模式。[Module API](https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html)

普通 Tensor 属性不自动成为 Parameter；普通 Python list 里的子模块也不等同 ModuleList 的注册行为。这是后面读大模型模块代码时要留意的区别，不必当前就大量使用魔法方法。

## 6. 调用 model 与调用 forward

```text
model(features)
→ nn.Module 的调用入口
→ 前向前 hooks 等框架处理
→ 你实现的 forward(features)
→ 前向后 hooks 等
→ 返回结果
```

我们负责定义输入怎样被加工，框架负责标准调用组织。`forward` 返回类型由你定义：Tensor、tuple、mapping 或结构化对象都可能。当前 BertClassifier 返回 logits Tensor；HF 的 AutoModel 通常返回包含 hidden states 的输出对象。不能因为都叫 model 就期待相同返回格式。

## 7. eval 与 no_grad 为什么要同时出现

`eval()` 改变 Dropout 等模块模式，不关闭自动微分。`no_grad()` 临时禁止普通运算的梯度记录，不关闭 Dropout。冻结参数则通常设置 requires_grad=False，并相应管理优化器。

训练下 Dropout 以概率 p 将元素置零，保留元素常按 $1/(1-p)$ 缩放，使期望尺度匹配；eval 下变成恒等映射。不是永久删除参数或神经元，也不改变 shape。[Dropout 文档](https://docs.pytorch.org/docs/stable/generated/torch.nn.Dropout.html)

本项目外层 model 刚构造后，预训练子模型可能已有加载时的模式设置；正式训练前显式 `model.train()`，验证前显式 `model.eval()`，不依赖隐含默认状态。

## 8. 一次训练步骤的责任分配

```python
optimizer.zero_grad()
logits = model(features)
loss = criterion(logits, labels)
loss.backward()
optimizer.step()
```

这段是通用形状示例，features 的形式必须匹配具体 forward。zero_grad 清理旧梯度；forward 产生当前预测；criterion 使用监督目标计算标量损失；backward 求梯度；step 执行优化规则。没有 step 就没有这一次通常意义的参数更新。

不要求 zero_grad 必须紧挨 logits 之前，但应在本轮 backward 前清掉不想累积的历史梯度。梯度累积训练会有意跨小批累积，属于另外明确的策略。默认行为和最佳顺序不要只凭记忆，参考实际优化器与代码。[自动微分说明](https://docs.pytorch.org/docs/stable/notes/autograd.html)

## 9. CrossEntropyLoss 接口，和 Softmax 的位置

当前句子二分类：logits 浮点 `[B,2]`，labels 整数类别 `[B]` 且 dtype long。`CrossEntropyLoss(logits,labels)` 内部进行稳定的相关运算，不要先把 logits 变成概率再当同一个接口输入。

预测类别可用 `logits.argmax(dim=-1)`；需要展示概率才算 `torch.softmax(logits,dim=-1)`。argmax 返回最大值位置，不是最大值本身。单个 batch 的正确率可比较 predictions 与 labels，但这不等于验证集性能，更不等于模型已充分训练。

语言建模则常有 logits `[B,T,V_size]` 与目标 `[B,T]`，需要按 API 规定调整轴或 reshape。不能把类别轴放在最后就不检查损失函数所要求的输入维度。词表大小与类别数只是任务输出空间不同。[CrossEntropyLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html)

## 10. CPU/GPU 与类型转换

```python
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = model.to(device)
input_ids = batch['input_ids'].to(device)
labels = batch['labels'].to(device)
```

模型与参与运算的输入需要在兼容设备上。Tensor `.to(...)` 一般返回转换后的 Tensor，若需保留结果应接住；Module `.to` 会修改其注册成员并返回自身。设备迁移不应把 input_ids 的整数含义变成浮点特征。

`tensor.item()` 从单元素 Tensor 得到 Python 数，用于打印 loss；不要用这个数继续作为可微 loss 调 backward。保存日志时 `loss.item()` 避免无意长期持有计算图；需要导出 NumPy 时，通常先根据情况 `detach().cpu().numpy()`。

## 11. “冻结 BERT”不是“停止所有学习”

可将 BERT 参数的 requires_grad 设为 False，只让分类头训练。此时文本仍经过 BERT 产生依输入变化的表示，只是不更新那些权重。调用 eval 是否关闭冻结 BERT 的 Dropout，是另一个设计选择；冻结与确定性特征提取要分别设置。

训练完后保存 state_dict 保存的是参数与持久 buffer，不自动包含完整数据集、所有 Python 类源代码、完整 RNG 与训练进度。精确恢复训练还常需要优化器、调度器、epoch/step 与随机状态等。这里只建立边界，完整 checkpoint 实现属于后续项目。

## 12. 自测与答案

**题 1**：`squeeze(0)` 对 `[4,64]` 得到 `[64]` 吗？

**答**：不会，第 0 轴不是 1，不能挤掉。`[0]` 会选一条；不要混同。

**题 2**：DataLoader 第一个 batch `[4,64]` 正常，最后 batch `[2,64]` 是 bug 吗？

**答**：不一定，总样本数不被 batch size 整除且不 drop_last 时很正常。模型不应把 B 写死。

**题 3**：在 `with no_grad()` 内 forward 后，loss.backward 为什么不工作？

**答**：相关计算通常没有构建所需自动微分图；训练 forward 不应包进这个推理上下文。

**题 4**：`model.eval()` 后还有 gradient，是否框架坏了？

**答**：不是，它只切模块模式，不关闭自动微分。
