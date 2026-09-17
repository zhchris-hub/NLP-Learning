# 附录 D｜36 道综合自测：从能听懂到能推导和排错

[返回目录](../README.md)

题目按依赖顺序排列。建议先写出输入/输出与理由，再展开答案；做错时回看对应章节，不用从头重读。这里的数值题与代码题均是教学构造，不是训练实验结果。

## D1. 表示、线性层与训练

### 01｜编号与向量
词表 8000 行，每行 32 维。三句话每句补到 10 token。input_ids、Embedding 表、lookup 输出分别多大？哪些是参数？
<details><summary>答案与解释</summary>

IDs `[3,10]`；表 `[8000,32]`；输出 `[3,10,32]`。表是参数，lookup 输出是当前输入产生的激活。句子变长不会自动让表行数增加。
</details>

### 02｜Linear 不要左右乘错
输入 X `[5,8]`，`nn.Linear(8,3)` 的 weight `[3,8]`。写出正确批量公式、输出 shape、含偏置的参数数。
<details><summary>答案与解释</summary>

`Y=X @ W.T + b`；输出 `[5,3]`；参数数 `3*8+3=27`。若写列向量公式 y=Wx+b，单样本 x 才应为列向量，不能混用批量形状。
</details>

### 03｜预测正确时的交叉熵
logits `[0,0]`，正确类别为 1。概率与 CE 损失各是多少？
<details><summary>答案与解释</summary>

概率 `[0.5,0.5]`，损失 `-log(0.5)=log2≈0.6931`。类别编号是1，不表示目标损失应该等于1。
</details>

### 04｜权重何时改变
参数 w=1，x=2，target=3，loss=0.5*(w*x-target)^2。SGD lr=0.1。forward、backward、step 后 w 分别是多少？
<details><summary>答案与解释</summary>

forward 后仍1；backward 后仍1，但梯度-2；step 后1.2。梯度计算与应用更新不是同一步。
</details>

### 05｜两个 Linear
`Linear(8,16)` 后直接 `Linear(16,2)`，无激活。函数表达上能否合并成一层？为什么仍可能有不同优化行为？
<details><summary>答案与解释</summary>

仿射复合仍是仿射，可合并成一层8→2。参数化不同会改变优化路径，但不能据此宣称加入了非线性表达能力。
</details>

### 06｜同一 ID 两次出现
同一 batch 中一个 ID 出现三次，反向传播会给该 ID 建三个新的参数向量吗？
<details><summary>答案与解释</summary>

不会，三次 lookup 指向同一参数行，梯度贡献汇总到该行；激活出现次数与参数行数量不同。
</details>

## D2. 循环、Seq2Seq 与注意力

### 07｜RNN 长度
同一层 RNN 输入从20步变为100步，权重集合是否乘5？运行和激活成本呢？
<details><summary>答案与解释</summary>

权重沿时间共享，不因长度乘5。重复计算和保留的中间激活通常随序列长度增加。
</details>

### 08｜LSTM 门的极端值
c_old=2，f=1，i=0，o=0。c_new 与 h_new 是什么？记忆是否被删除？
<details><summary>答案与解释</summary>

c_new=2，h_new=0。cell 可以保留，输出被抑制；这是保留和读出的分离。
</details>

### 09｜输出门不足以决定输出
知道 o=0.5，能否确定 h？还缺什么？
<details><summary>答案与解释</summary>

缺当前 c，因为 h=o*tanh(c)。同一门值搭配不同 cell 会有不同输出。
</details>

### 10｜教师强制移位
真实目标为“我 / 爱 / 猫 / EOS”。写出四个 Decoder 输入和四个监督目标。
<details><summary>答案与解释</summary>

输入 `BOS/我/爱/猫`；目标 `我/爱/猫/EOS`。因果 Transformer 还需限制每个输入位置只能读自身及左边。
</details>

### 11｜Attention 的加权和
values 为 `[1,0]`、`[0,2]`、`[2,2]`，权重 `[0.2,0.3,0.5]`。context 是什么？是否只取了最大权重的第三项？
<details><summary>答案与解释</summary>

context=`[0.2+0+1.0,0+0.6+1.0]=[1.2,1.6]`。不是单独取第三项，是全部 value 的连续加权和。
</details>

### 12｜self/cross 与 score
一个模块 Q 来自 Decoder，K/V 来自 Encoder，score 使用缩放点积。它是传统还是现代、self还是cross？
<details><summary>答案与解释</summary>

可明确说是cross-attention，score为scaled dot-product。“传统/现代”不是精确互斥数学类型，应避免用它代替来源、score、mask等独立说明。
</details>

### 13｜QKV shape
Q `[2,4,3]`，K `[2,7,3]`，V `[2,7,5]`，B=2。scores 与 output 多大？
<details><summary>答案与解释</summary>

scores `[2,4,7]`，output `[2,4,5]`。四个query各获得一个五维读出。K转置只交换最后两轴。
</details>

### 14｜Softmax 的平移不变性
同一行 logits 全部加100，会改变分布吗？全部乘2呢？
<details><summary>答案与解释</summary>

加相同常数不变，指数共同因子相消；乘2通常变尖锐，相当于温度减半。并不是所有线性变化都无影响。
</details>

### 15｜多头拼接
输入 `[3,5,12]`，4个头各输出 `[3,5,3]`。拼接后哪一轴增大？
<details><summary>答案与解释</summary>

最后特征轴，得到 `[3,5,12]`；不是序列轴变20。位置数保持5。
</details>

### 16｜LayerNorm
对 x=[1,2,3]，忽略epsilon且gamma=1,beta=0，求均值、方差、标准化值。
<details><summary>答案与解释</summary>

均值2，方差2/3，输出约[-1.2247,0,1.2247]。它不是概率，可有负数。
</details>

## D3. Transformer、BERT、GPT 与缓存

### 17｜Block 与长度
前缀长度9，经过12个标准 Decoder Block 后，hidden 的位置轴是9、12还是21？
<details><summary>答案与解释</summary>

仍是9；生成循环选择新token并追加后才变10。深度不等于输出文本长度。
</details>

### 18｜首步 BOS
只有一个目标token时 attention 权重为1，为什么不能说整个self-attention完全无作用？
<details><summary>答案与解释</summary>

仍有value/输出投影、残差等计算，只是没有多key竞争。BOS与位置也提供开始信号，源内容则通过其他条件通道输入。
</details>

### 19｜GPT 没有 Encoder
用户要求翻译一句英文，decoder-only 如何利用英文？
<details><summary>答案与解释</summary>

英文与任务描述放进同一前缀，后部回答位置通过因果self-attention读取；不是只给BOS又期待凭空知道原文。
</details>

### 20｜旧 Q 也不变
在确定性因果推理中追加未来token，旧Q通常也不变。为何缓存主要保存KV？
<details><summary>答案与解释</summary>

新query仍需读历史KV，而旧query对新增位置的计算通常没有用途。是否变化与是否值得缓存是不同问题。
</details>

### 21｜缓存失效
把prompt中第3个token改掉，能继续无条件使用完整旧缓存吗？
<details><summary>答案与解释</summary>

不能。该位置及依赖它的后续表示可能变化；相同前缀部分在其余条件一致时可能复用，不能复用全部。
</details>

### 22｜MLM 的 selected 与 MASK
一段有100个可选正文token，按原始比例选约15个预测。它们是否全部一定显示MASK？
<details><summary>答案与解释</summary>

不一定，经典80/10/10作用于被选位置，其中一部分随机替换或保持原样，仍参与损失。比例是采样策略而非每短句精确数量保证。
</details>

### 23｜MASK 的 attention_mask
某正文位置被替成MASK，它的attention_mask应自动设0吗？
<details><summary>答案与解释</summary>

通常仍是1，它是需要参与计算和预测的有效占位token。输入扰动与注意力连接屏蔽不同。
</details>

### 24｜CLS 与pooler
`last_hidden_state[:,0,:]` 与 `pooler_output` 必然逐元素相同吗？
<details><summary>答案与解释</summary>

不必，经典BERT pooler还会对CLS做dense+tanh。当前自定义分类器用raw CLS。
</details>

## D4. 解码与后训练

### 25｜Top-p 边界
概率 `[0.45,0.30,0.15,0.10]`，p=0.8。保留几项，为什么？
<details><summary>答案与解释</summary>

前三项，因为前两项仅0.75，第三项使累计到0.90，达到/超过0.8。不能把刚跨阈值的第三项删掉后只留0.75。
</details>

### 26｜Greedy 与温度
logits `[1,5,2]`，正温度0.5与2下Greedy分别选哪个位置？
<details><summary>答案与解释</summary>

都选位置1，正缩放不改变排序。温度对采样分布有影响，不必改变argmax。
</details>

### 27｜SFT 是不是只要给标注文件就结束
给模型准备1000组指令回答后，尚未前向/反传/step，是否已经完成SFT？
<details><summary>答案与解释</summary>

没有，只准备好了监督数据。SFT是参数学习过程，还要损失与优化。
</details>

### 28｜DPO 相对差距
chosen相对参考log概率提升0.6，rejected提升0.1，beta=2。DPO log-sigmoid中的量与损失约多少？
<details><summary>答案与解释</summary>

量为2*(0.6-0.1)=1，损失约0.313。它关心相对参考的pair差，不仅是孤立绝对概率。
</details>

## D5. Python 与工程合同

### 29｜keys() 打印很长
`KeysView({...Tensor...})` 出现了很多数，怎样只看字段名？
<details><summary>答案与解释</summary>

`list(batch.keys())`。视图的repr展示了底层映射，不意味着keys迭代得到value。
</details>

### 30｜两个星号
函数 `f(a,b)`，d={'a':1,'b':2}。`f(**d)` 与 `f(d)` 有什么区别？
<details><summary>答案与解释</summary>

前者展开成f(a=1,b=2)；后者把整个dict作为第一个位置实参，还缺b。这里**不是解引用。
</details>

### 31｜getitem 返回shape
每次getitem返回input_ids `[1,64]`，默认DataLoader取4条。为什么BERT可能报输入维数错误？
<details><summary>答案与解释</summary>

stack后变 `[4,1,64]`，比所需 `[4,64]` 多一个singleton轴。对单样本字段先squeeze(0)再由loader加batch。
</details>

### 32｜labels是否输入模型
自定义forward只收ids/mask/token_types，batch另有labels。怎样调用而不丢监督？
<details><summary>答案与解释</summary>

显式传输入字段或新建不含labels的features字典，labels另行传criterion；不要将标签当文本输入，也不要因为过滤特征就永久删掉监督目标。
</details>

### 33｜参数初始化与forward
`model=BertClassifier(name)` 与 `logits=model(...)` 分别做什么？
<details><summary>答案与解释</summary>

前者实例化、初始化/加载部件；后者经Module调用机制执行forward加工当前输入。创建模型不等于已运行某个batch。
</details>

### 34｜模式与梯度
eval模式下调用loss.backward成功，是否不正常？no_grad下Dropout仍随机，是否不正常？
<details><summary>答案与解释</summary>

都可能正常。eval不关闭梯度；no_grad不切Dropout模式。它们职责不同。
</details>

### 35｜真实项目完成判据
现在已有Dataset与model.forward，能否马上把仓库标成“训练完成并获得高F1”？
<details><summary>答案与解释</summary>

不能。要有真实执行、训练日志、独立验证/测试与协议。toy数据仅用于排错，不应虚构指标或泛化结论。
</details>

### 36｜总数据流口述
不用看正文，解释从CSV一行到参数更新，分别在哪一步得到str、dict、Tensor[T]、Tensor[B,T]、Tensor[B,T,d]、logits[B,2]和loss。
<details><summary>答案与解释</summary>

CSV由DictReader得到字段dict，转换label为int后放入list；Dataset取一条text(str)，tokenizer生成映射Tensor[1,T]，squeeze得[T]并加标量labels；DataLoader同key stack成[B,T]与labels[B]；BERT产生[B,T,d]，取CLS[B,d]，分类Linear输出[B,2]；loss比较logits与labels，backward求参数梯度，optimizer.step应用更新。每一步应说清对象类型和消费者，而不只背函数名。
</details>
