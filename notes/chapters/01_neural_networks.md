# 01｜神经网络、损失与训练：参数究竟什么时候改变

[返回目录](../README.md) · [上一章](00_map_and_notation.md) · [下一章](02_tokenization.md)

## 1. 从一个神经元重新接起

给一个输入向量 $x=[x_1,\ldots,x_d]$，最简单的单元先计算加权和：

$$
z=\sum_{i=1}^d w_i x_i+b,
\qquad a=\phi(z).
$$

$x_i$ 是当前样本的特征值；$w_i$ 是该特征的可训练权重；$b$ 是偏置；$\phi$ 是激活函数。名字里都有“值”，但身份不同：换输入会让 $z,a$ 变化，不要求 $w,b$ 变化。训练要学的是“怎样组合输入”，而不是给每个输入单独记一套参数。

举一个人为构造的手算例子：$x=[2,-1]$，$w=[0.5,1.5]$，$b=0.2$。那么 $z=1-1.5+0.2=-0.3$。如果 $\phi$ 是 ReLU，则输出 0。这里并没有任何学习，只有用当前参数计算结果。

## 2. 全连接层与 ANN

多个神经元并排，就得到全连接层。`nn.Linear(768,2)` 有两个输出单元，每个都读取 768 个输入特征：

$$
z_0=\sum_{j=1}^{768}W_{0j}x_j+b_0,\qquad
z_1=\sum_{j=1}^{768}W_{1j}x_j+b_1.
$$

一批输入按行排列时：

$$
X:[B,768],\quad W:[2,768],\quad b:[2],\quad Z=XW^\top+b:[B,2].
$$

两个输出单元不意味着两个独立的大模型；只是同一层的两个不同加权和。参数数为 $768\times2+2=1538$。这个计算可以直接对照[PyTorch Linear](https://docs.pytorch.org/docs/stable/generated/torch.nn.Linear.html)。

你把 BERT 分类头联想到最初的 ANN 是正确的：BERT 产生上下文化特征，小型全连接层把特征变成当前任务分数。它不是一个神秘的新分类算法。严格地说，单个 Linear 是一层，不等于“多层 ANN”。

## 3. 为什么需要非线性

如果连续两层都只有线性/仿射变换：$h=W_1x+b_1$，$y=W_2h+b_2$，代入得到 $y=(W_2W_1)x+(W_2b_1+b_2)$。它们仍然可以合并成一层。深度增加了，函数族却没有因此获得一般的非线性表达能力。

ReLU、tanh、sigmoid、GELU 等让网络能表达更复杂的关系，但用途不同。sigmoid 常用于门控或二元概率；tanh 输出有正有负，常用于循环候选状态；GELU 出现在 BERT 的前馈网络。激活并不是“一律接在最后”，具体位置由结构决定。

分类的最后一层通常先输出任意实数 logits；如果后面接 `CrossEntropyLoss`，不要预先 Softmax。损失内部会用数值稳定的方式组合 log-softmax 和目标类别的负对数似然。[交叉熵文档](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html)

## 4. logits、概率、标签、损失是四步

假设二分类得分 $z=[1,2]$，则 Softmax 后：

$$
p_0=\frac{e^1}{e^1+e^2}\approx0.269,
\quad p_1\approx0.731.
$$

若真实标签 $y=1$，交叉熵 $\mathcal L=-\log p_1\approx0.313$。若标签是 0，同样的输出对应损失约 1.313。可见损失不是“这个向量看起来好不好”，而是**预测与当前监督目标是否相符**。

对 $C$ 类、$B$ 条样本的类别编号监督：

$$
\mathcal L=-\frac1B\sum_{b=1}^B\log p_{b,y_b},
\qquad p_{b,c}=\frac{e^{z_{b,c}}}{\sum_{j=1}^Ce^{z_{b,j}}}.
$$

当前项目中 logits 是浮点张量 `[B,2]`，labels 是 `torch.long` 的 `[B]`。这里讲的是类别编号形式；交叉熵也支持某些浮点目标分布，不能把“所有 CE 标签永远必须 long”当成无条件规则。

## 5. 反向传播不等于参数更新

```mermaid
flowchart LR
    A[当前参数与输入] --> B[forward 得到 logits]
    B --> C[loss 与标签比较]
    C --> D[backward 计算梯度]
    D --> E[optimizer.step 更新参数]
    E --> A
```

对于普通 SGD：

$$
\theta_{new}=\theta_{old}-\eta\nabla_\theta\mathcal L.
$$

梯度说明损失对参数微小变化的敏感方向。`loss.backward()` 负责把这些导数算出来，通常累积进参数 `.grad`；`optimizer.step()` 才按照优化规则修改参数；`zero_grad()` 清理旧梯度，避免不想要的累积。[Autograd 机制](https://docs.pytorch.org/docs/stable/notes/autograd.html)

以标量为例：$\hat y=wx$，$\mathcal L=\tfrac12(\hat y-y)^2$。当 $x=2,y=3,w=1$，预测是 2，损失是 0.5，梯度为 $(wx-y)x=-2$。学习率 0.1 时更新到 $w=1.2$。下一次前向才使用新权重，预测变成 2.4。

这说明“forward 用一套固定参数计算”既适用于推理，也适用于正常训练的一次前向；不能据此推断“模型一定早已训练完”。模型可处于训练中，只是更新发生在这次计算之后。

## 6. 四种经常混在一起的循环

| 名词 | 在推进什么 | 是否通常更新参数 |
|---|---|---|
| RNN 时间步 | 序列中的下一个位置 | 不因读一个 token 自动更新 |
| Transformer 层 | 同一批表示的更深加工 | 不因过一层自动更新 |
| 生成步 | 向输出追加一个 token | 常规推理不更新 |
| Optimizer step | 应用一次优化器更新 | 是 |

Epoch 是训练集的一轮遍历，不是一个 forward，也不一定只更新一次。20 条样本、batch size 4、不丢尾批时，一轮有 5 个 batch；若每批更新一次就有 5 次 optimizer step。梯度累积又会让“batch 数”和“step 数”不同。

当年我们用“整句话跑完再算损失”帮助理解 RNN，那是某种课堂流程，不是所有任务必须如此：逐位置损失可边计算边累加；截断反向传播可以按片段更新；完整句子级分类则常在最后状态处计算损失。始终区分损失的定义、计算时机和优化器更新时机。

## 7. 一个可运行的参数更新观察实验

```python
import torch

w = torch.nn.Parameter(torch.tensor(1.0))
optimizer = torch.optim.SGD([w], lr=0.1)
x = torch.tensor(2.0)
target = torch.tensor(3.0)

optimizer.zero_grad()
prediction = w * x
loss = 0.5 * (prediction - target) ** 2
print('forward 后 w:', w.item())
loss.backward()
print('backward 后 w:', w.item(), 'grad:', w.grad.item())
optimizer.step()
print('step 后 w:', w.item())
```

前三个应关注的值是 `1.0`、`1.0 且 grad=-2.0`、约 `1.2`。小数输出存在浮点舍入，不应要求文本逐字相同。这个实验不需要下载任何模型。

## 8. train、eval、no_grad 与冻结不是同义词

`model.train()`/`model.eval()` 改变某些模块的执行行为，例如 Dropout；它们不是“开始学习/停止学习”按钮。`torch.no_grad()` 暂时禁止记录普通梯度计算图；`requires_grad=False` 表示某参数不需要梯度；优化器是否包含这个参数也是另一件事。

因此，一个 model 在 eval 模式下仍可以计算梯度；一个 model 在 train 模式下也能放在 no_grad 中只做前向。推理常用 `eval + no_grad`，原因是希望同时得到推理行为和较少的自动微分开销。[Autograd 的 evaluation-mode 说明](https://docs.pytorch.org/docs/stable/notes/autograd.html#evaluation-mode-nn-module-eval)

更细的边界：常规前向不由优化器更新权重，但某些模块会更新运行统计等 buffer，Dropout 也会随机改变激活。说“前向过程中任何东西都绝不变化”不准确。

## 9. 课内疑问与自测

**疑问：把所有参数都冻结，模型就不能读上下文了吗？** 仍然能。固定权重的 Transformer 仍依据不同输入计算不同注意力和隐藏表示。“能适应当前上下文”与“改变长期权重”是不同机制。

**疑问：两个 Linear 之间不加激活，能算更复杂的深层网络吗？** 从单纯函数表达上仍可合并为仿射变换。参数化和优化路径可能不同，但不能据此声称获得一般非线性能力。

**自测 1**：两条样本的标签为 `[0,1]`，类别数为 2，logits 应为 `[2]` 还是 `[2,2]`？

**答案**：`[2,2]`，两条样本各有两个类别分数；标签只需要每条一个正确类别编号，所以是 `[2]`。

**自测 2**：调用 backward 后不调用 step，会怎样？

**答案**：得到/累积梯度，但常规优化器并未应用更新。再次训练前若不清理梯度，会把后续梯度叠到旧值上。

**自测 3**：数据、算法、算力够不够概括学习系统？

**答案**：它们是有用的宏观概括，但具体工程还受目标设计、数据质量、评估协议、优化稳定性、内存与带宽、部署约束影响。模块划分更多不自动意味着更好，也不自动意味着参数按倍数增长。
