# 附录 C｜中英文术语与代码名词表

[返回目录](../README.md)

本表用于阅读时快速定位，不代替章节推导。同一个英文词可能有多种上下文含义，尤其 state、weight、mask 和 dimension。

## C1. 数据与表示

| 英文/代码 | 中文 | 在本课程中的含义 |
|---|---|---|
| NLP | 自然语言处理 | 处理、表示与生成语言的任务领域 |
| Token | 词元 | tokenizer 选择的离散编码单位 |
| Tokenizer | 分词/编码器 | 文本与 token/ID 的转换工具 |
| Vocabulary | 词表 | token 与编号的对应资源 |
| WordPiece | 子词方法 | BERT 使用的经典词元组织方式 |
| BPE | 字节对编码 | 逐步合并相邻单位的子词思路 |
| Embedding | 嵌入 | 连续向量表示或其查表模块，需看上下文 |
| Lookup | 查表 | 用 ID 取参数表对应行 |
| One-hot | 独热表示 | 只有一个位置为 1 的离散指示向量 |
| Contextual representation | 上下文化表示 | 依赖当前上下文计算的向量 |
| Hidden state | 隐藏状态 | 网络内部表示，不是原始文本 |
| Parameter | 参数 | 优化器更新的长期可训练量 |
| Activation | 激活 | 当前输入经过网络计算得到的中间值 |
| Gradient | 梯度 | 损失对变量/参数的局部导数 |
| Buffer | 缓冲状态 | Module 管理但非普通参数的状态，如某些统计量 |
| Feature dimension | 特征维度 | 每个位置向量的宽度 d |
| Sequence length | 序列长度 | 当前 token 位置数量 T |
| Batch size | 批大小 | 一次处理的独立样本数量 B |

## C2. 网络结构

| 英文/代码 | 中文 | 关键区别 |
|---|---|---|
| ANN / MLP | 人工神经网络/多层感知机 | 前馈特征变换的基础 |
| Linear / Fully Connected | 线性/全连接层 | 学习输入特征到输出分数/特征的映射 |
| RNN | 循环神经网络 | 用前一状态递推当前状态 |
| BPTT | 随时间反向传播 | 对展开的循环计算图求导 |
| LSTM | 长短期记忆网络 | 分开 cell 更新与 hidden 输出 |
| GRU | 门控循环单元 | 用重置/更新门维护主要状态 |
| Forget gate | 遗忘门 | 控制旧 cell 保留 |
| Input gate | 输入门 | 控制候选写入 |
| Output gate | 输出门 | 控制 cell 如何形成 hidden |
| Cell state | 单元状态 | LSTM 中 c 的保留通道 |
| Reset gate | 重置门 | 影响 GRU 候选对历史的使用 |
| Update gate | 更新门 | 新旧状态混合；符号约定需核对 |
| Encoder | 编码器 | 将条件序列转为内部表示的角色 |
| Decoder | 解码器 | 按目标前缀/条件形成输出预测的角色 |
| Seq2Seq | 序列到序列 | 输入序列映射成另一条序列 |
| Attention | 注意力 | 匹配、归一化并聚合可读内容 |
| Query / Key / Value | 查询/键/值 | 查询特征、匹配特征、被读取内容 |
| Self-Attention | 自注意力 | Q 与 K/V 来自同一序列表示来源 |
| Cross-Attention | 交叉注意力 | Q 与 K/V 来自不同来源 |
| Scaled Dot-Product | 缩放点积 | 点积分数除以 sqrt(dk) |
| Multi-Head | 多头 | 多组投影与注意力读出 |
| FFN | 前馈子网络 | 通常逐位置的非线性特征变换 |
| Residual connection | 残差连接 | 当前输入与子层输出相加 |
| LayerNorm | 层归一化 | 常对每位置最后 d 维作标准化与仿射变换 |
| Block / Layer | 模块/层 | 可堆叠的表示加工单元，不等于生成一步 |
| Positional encoding | 位置编码 | 把位置信息加入计算的机制 |
| Pooling | 池化/聚合 | 将多个位置表示变成任务所需摘要 |
| Classification head | 分类头 | 隐藏表示到类别 logits |
| LM head | 语言模型输出头 | 隐藏表示到词表 logits |

## C3. 训练、解码与工程

| 英文/代码 | 中文 | 关键含义 |
|---|---|---|
| Pretraining | 预训练 | 下游适配前进行的通用参数学习 |
| Fine-tuning | 微调 | 基于已有参数继续针对任务训练 |
| Self-supervised | 自监督 | 监督目标由数据自身构造 |
| Teacher forcing | 教师强制 | 训练中使用真实目标前缀 |
| MLM | 掩码语言建模 | 预测被选中位置的原 token |
| CLM | 因果语言建模 | 按前缀预测下一 token |
| NSP | 下一句预测 | 原始 BERT 的句关系目标 |
| SFT | 监督微调 | 使用示范输出/标签继续训练 |
| Instruction tuning | 指令微调 | 训练按自然语言指令完成任务 |
| RLHF | 人类反馈强化学习 | 利用人类反馈的强化学习路线 |
| Reward Model | 奖励模型 | 对条件回答提供标量评分 |
| PPO | 近端策略优化 | 一种强化学习优化方法 |
| DPO | 直接偏好优化 | 直接优化相对参考的成对偏好目标 |
| Reference model | 参考模型 | 比较/约束当前策略偏移的基准 |
| Logits | 未归一化分数 | 可为任意实数，不是概率 |
| Softmax | 指数归一化 | 将同轴分数变成概率/聚合系数 |
| Cross entropy | 交叉熵 | 衡量预测分布与目标的损失 |
| Greedy | 贪心 | 每步选最大分数 |
| Sampling | 采样 | 按分布随机选项 |
| Temperature | 温度 | 调整分数差距与分布尖锐程度 |
| Top-k / Top-p | 候选过滤 | 数量限制/累计概率质量限制 |
| Autoregressive | 自回归 | 输出依赖已有输出前缀 |
| Prompt | 提示上下文 | 当前生成前已提供的条件 |
| Chat template | 聊天模板 | 把角色消息序列化为模型输入格式 |
| Context window | 上下文窗口 | 当前计算可使用的序列范围/容量 |
| KV Cache | KV 缓存 | 特定前缀每层 K/V 激活的复用 |
| Prefill | 前缀计算 | 一次处理已知 prompt 建缓存 |
| Decode step | 增量解码步 | 新位置通过模型并预测下一项 |
| Padding | 填充 | 用 PAD 补成规则长度 |
| Truncation | 截断 | 裁去超出限制的输入部分 |
| Attention mask | 注意力掩码 | 控制允许读取哪些位置/连接 |
| Loss mask | 损失掩码 | 控制哪些输出位置计目标损失 |
| Epoch | 轮次 | 数据集的一轮遍历 |
| Optimizer step | 优化步骤 | 应用一次参数更新 |
| Checkpoint | 检查点 | 保存模型及可能的训练状态 |
| Upstream | 上游 | 学习/依赖的原始项目来源 |
| Baseline | 基线 | 作为比较起点的明确定义方案 |
| Ablation | 消融 | 受控去掉/替换组件分析贡献 |

## C4. Python 与 PyTorch 读法

| 写法 | 读法 |
|---|---|
| `self.x` | 当前对象的 x 属性 |
| `obj.method()` | 调用对象上的可调用成员 |
| `Class.from_pretrained(...)` | 通过库的加载入口取得实例 |
| `obj(...)` | 调用对象的可调用协议 |
| `mapping['key']` | 取指定字段的值 |
| `mapping.keys()` | 字段名视图 |
| `mapping.items()` | key/value 对的可迭代视图 |
| `**mapping` | 调用时展开成关键字实参 |
| `*sequence` | 调用时展开成位置实参 |
| `__init__` | 实例初始化方法 |
| `__getitem__` | 定义下标取值行为 |
| `__len__` | 定义 len 行为 |
| `forward` | Module 的前向计算逻辑 |
| `next(iter(loader))` | 创建遍历并取第一批 |
| `.squeeze(0)` | 仅当第 0 轴长度为 1 时移除它 |
| `.shape` | Tensor 形状属性 |
| `.dtype` | Tensor 元素类型 |
| `.to(device)` | 转换/移动到目标设备 |
| `.item()` | 单元素 Tensor 转 Python 数 |
| `.detach()` | 得到与当前计算图梯度历史分离的 Tensor |
| `.eval()` | 切模块执行模式，不等于禁止梯度 |
| `torch.no_grad()` | 临时不记录普通自动微分图 |
| `optimizer.zero_grad()` | 清理已存梯度 |
| `loss.backward()` | 求导并累积梯度 |
| `optimizer.step()` | 用优化规则更新参数 |

进一步读法见[第 19 章](../chapters/19_python_reading.md)、[第 20 章](../chapters/20_pytorch_engineering.md)。
