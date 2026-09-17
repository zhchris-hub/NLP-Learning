# 附录 B｜我们的疑问与误区索引

[返回目录](../README.md)

这些条目按对话中的真实困惑重新表述，不冒充逐字引文。每条给出可直接复习的结论与回读章节。最重要的不是记住“我曾经错了什么”，而是下次遇到类似接口时能主动分清层次。

## B1. 表示与训练

**01｜Token ID 是不是已经带语义的数字？** 不是，它是词表索引；数值大小没有固有语义。Lookup 后的向量才是可学习连续表示。[Embedding](../chapters/03_embedding.md)

**02｜Embedding 和最后 hidden state 是同一个向量吗？** 不同。前者可指词表行，后者已经过上下文网络；shape 一样不代表角色相同。[Embedding](../chapters/03_embedding.md)

**03｜同一个词不同语境的变化是不是新加时间维？** 不是，位置轴与特征轴已经存在，变化通常是表示数值。比较多字符词时还要明确 token 对齐。[Embedding](../chapters/03_embedding.md)

**04｜forward 中权重固定，是否只能是推理？** 不是，训练也先用当前参数前向计算，再由损失与梯度决定更新。[训练](../chapters/01_neural_networks.md)

**05｜backward 已经把模型改好了吗？** 普通训练中它求/累积梯度，optimizer.step 才应用更新。[训练](../chapters/01_neural_networks.md)

**06｜每读一个 RNN token 都要更新参数吗？** 不自动如此。token 步与优化器步不同，同层沿时间共享参数。[RNN](../chapters/05_rnn.md)

**07｜序列十倍长，RNN 参数也十倍吗？** 不因长度本身变十倍，增加的是重复计算与激活。[RNN](../chapters/05_rnn.md)

**08｜必须整句话结束才能有 loss 吗？** 不一定，任务可定义逐位置/片段损失。完整句子分类只是教学例子。[RNN](../chapters/05_rnn.md)

## B2. 循环状态与注意力

**09｜LSTM 的 c 和 h 是两份互不相关的记忆？** 不是，常见关系是 h=o⊙tanh(c)。c 的保留与 h 的当下读出有分工。[LSTM](../chapters/06_lstm_gru.md)

**10｜输出门关掉就把记忆删了？** 不一定，h 可小而 c 仍保留；输出抑制与 cell 遗忘不同。[LSTM](../chapters/06_lstm_gru.md)

**11｜门值本身就是训练参数？** 门值是当前输入算出的激活，生成门的矩阵/偏置才是参数。[LSTM](../chapters/06_lstm_gru.md)

**12｜LSTM 从源头彻底消灭了梯度消失？** 它改善路径但无万能保证，遗忘门长乘积仍可能收缩。[LSTM](../chapters/06_lstm_gru.md)

**13｜Attention 是更复杂的 LSTM 门？** 不等价。门控突出状态更新，Attention 突出跨位置读取；两者可同时使用。[传统 Attention](../chapters/08_attention_origins.md)

**14｜Attention 最早由 Transformer 提出？** 不是，之前已有神经翻译注意力工作。Transformer 组织了主要基于注意力的架构。[传统 Attention](../chapters/08_attention_origins.md)

**15｜传统 Attention 就是 cross，现代就是 self？** 不是。输入来源、score 形式、mask、头数是分别可变的轴。[传统 Attention](../chapters/08_attention_origins.md)

## B3. QKV、Block 与矩阵

**16｜QK 就是可训练的位置权重矩阵？** 要分三层：投影参数 W、配对分数 QKᵀ、softmax 后系数 A。[矩阵 Attention](../chapters/09_qkv_matrix.md)

**17｜K 转置代表反着读句子？** 不代表，它交换位置/特征轴以便矩阵乘法配对。[矩阵 Attention](../chapters/09_qkv_matrix.md)

**18｜矩阵式 Attention 比逐个 query 多一个新原理？** 没有，它把同构点积和聚合批量组织起来。[矩阵 Attention](../chapters/09_qkv_matrix.md)

**19｜除以 sqrt(dk) 就变概率？** 不会，缩放控制分数尺度，Softmax 才归一化。[矩阵 Attention](../chapters/09_qkv_matrix.md)

**20｜多个头各自必然学一种互补功能？** 不保证，投影可分化但也可冗余。[多头](../chapters/10_multihead.md)

**21｜更多头必然把参数乘头数？** 固定总宽度、减小每头宽度时不必。成本比较要说清固定条件。[多头](../chapters/10_multihead.md)

**22｜Block 输出仍是向量，究竟干了什么？** 同 shape 的表示数值和依赖关系改变；一条序列仍是位置×特征，不会自动缩成一个 token。[Block](../chapters/11_transformer_block.md)

**23｜每个残差都加最开始那个 embedding？** 通常加当前子层的输入，下一子层有自己的输入。[Block](../chapters/11_transformer_block.md)

**24｜残差就是无损永久保存原输入？** 不是，后续相加、归一化和映射仍可改变信息。[Block](../chapters/11_transformer_block.md)

**25｜LayerNorm 沿 batch 把所有句子混起来？** 常见 LayerNorm(d) 对每位置最后 d 维单独处理。[Block](../chapters/11_transformer_block.md)

**26｜一个 Decoder Block 生成一个 token？** 不对，前缀通常过完整 stack，再由输出头与解码选择新增 token。[Encoder–Decoder](../chapters/12_encoder_decoder.md)

**27｜Linear(768,2) 是一种全新 NLP 模块？** 它就是熟悉的全连接层，把句子特征变两个分数。[基础网络](../chapters/01_neural_networks.md)

**28｜X[B,768] 与 W[2,768] 可直接写 WX？** 这些 shape 下应 XWᵀ；列向量时 y=Wx+b 才匹配。[记号](../chapters/00_map_and_notation.md)

## B4. 生成、缓存与预训练

**29｜首步只有 BOS，self-attention 完全无作用？** 唯一 key 权重为 1，但投影/残差等仍工作；源信息主要由额外条件通道提供。[完整 Decoder](../chapters/12_encoder_decoder.md)

**30｜GPT 删除 Encoder 后还需要从 cross-attention 找源文？** 标准 decoder-only 把源条件直接放到 token 前缀，self-attention 可读取。[GPT](../chapters/15_gpt.md)

**31｜GPT 的 pretrained 是哪一层？** 它描述训练历史，不是必须有个同名网络层。[GPT](../chapters/15_gpt.md)

**32｜无标签预训练只能学语法，不能学语义？** 过度二分，预测文本可能利用语义；下游微调使其适应明确任务标准。[BERT](../chapters/14_bert.md)

**33｜BERT 不能生成，所以只能用 MLM 训练？** 不对，架构可配多种目标，MLM 是经典目标之一。[BERT](../chapters/14_bert.md)

**34｜多个 MLM 空位一定一个个补？** 标准训练通常一次前向、选中位置并行计算损失，不是默认自回归补空。[BERT](../chapters/14_bert.md)

**35｜Q 会变化而 K/V 永远不变，所以只缓存 KV？** 对同一旧因果位置，Q 也可不变；缓存差别在后续是否需要。[KV Cache](../chapters/13_kv_cache.md)

**36｜所有层的 Wq/Wk/Wv 和 KV 都一样？** 通常不是；位置间共享层内参数，层间通常独立且表示不同。[KV Cache](../chapters/13_kv_cache.md)

**37｜新 token 选出来时它的 KV 已经在缓存？** 它需要作为下一轮输入经过各层，才产生自己的 KV。[KV Cache](../chapters/13_kv_cache.md)

**38｜推理没有未来，所以重算整个前缀可去掉 causal mask？** 早期位置相对自身仍有未来，去掉会改变高层表示；单最新 query 情况另论。[KV Cache](../chapters/13_kv_cache.md)

**39｜缓存可以跨训练更新永久复用？** 通常不能，权重更新会改变激活；prefix/位置改变也需重评估。[KV Cache](../chapters/13_kv_cache.md)

## B5. Mask、后训练与解码

**40｜attention_mask=0 就是放了 MASK token？** 不是，MASK token 一般仍是有效输入位置；PAD/causal/loss 是不同控制。[工程输入](../chapters/18_llm_inputs.md)

**41｜PAD 被 mask 后每层输出必为零？** 不保证，mask 常约束被读 key；PAD query 与残差等仍能输出非零。[工程输入](../chapters/18_llm_inputs.md)

**42｜CLS 是每个句子前面各一个？** 经典 BERT 一条联合输入样本有一个开头 CLS，句子对通常也只一个。[BERT](../chapters/14_bert.md)

**43｜SFT 与 Instruction Tuning 二选一？** 常可同时成立，一个强调监督微调方式，一个强调指令任务组织。[后训练](../chapters/16_post_training.md)

**44｜偏好对齐必须先训练 RM 再 PPO？** 不是，DPO 等有其他训练方式。[后训练](../chapters/16_post_training.md)

**45｜DPO 必定让每个 chosen 绝对概率上升、rejected 下降？** 严格目标是相对参考策略的偏好差距，单样本绝对概率不必按这个口号单调变化。[后训练](../chapters/16_post_training.md)

**46｜60%概率是这轮选六个 token？** 不是，一轮普通 sampling 抽一个，很多次同分布抽样的频率才接近概率。[解码](../chapters/17_decoding.md)

**47｜Top-k、Top-p、Sampling 必须三选一？** 不是，前两者过滤候选，后者最终抽样。[解码](../chapters/17_decoding.md)

**48｜Greedy 前还需要温度与 Top-k/Top-p？** 通常无实际选词效果，正温度不改排序，正常过滤保留最大项。[解码](../chapters/17_decoding.md)

## B6. 代码与项目

**49｜Python 没声明类型，就没有类型？** 对象有运行时类型，可用 type/isinstance、shape 和来源追踪。[Python](../chapters/19_python_reading.md)

**50｜model(**inputs) 的两个星号是解地址？** 不是，是关键字实参展开；映射 key 对应参数名。[Python](../chapters/19_python_reading.md)

**51｜tokenizer(text) 与 tokenizer.tokenize(text) 是同一种返回？** 前者准备完整输入，后者主要给 token 字符串列表。[HF](../chapters/21_huggingface.md)

**52｜getitem 返回什么由 PyTorch统一规定成我们的字典？** 不是，返回格式由数据/整理/模型接口共同约定；当前字典是一种清晰选择。[项目](../chapters/22_project02_walkthrough.md)

**53｜squeeze(0) 是把任意 B 条压成一条？** 不是，只移除大小为 1 的轴；不能把 `[4,T]` 自动变 `[T]`。[PyTorch](../chapters/20_pytorch_engineering.md)

**54｜Dataset 的 labels 会进入 BERT 当答案被偷看？** 当前自定义模型只收输入字段，labels 留给损失；全部 `**batch` 会因签名不匹配报错。[项目](../chapters/22_project02_walkthrough.md)

**55｜model.eval() 就冻结参数且禁用梯度？** 不等同，它切模块模式；no_grad 与 requires_grad 是不同控制。[PyTorch](../chapters/20_pytorch_engineering.md)

**56｜forward 写完、shape 正确，整个项目就完成？** 还需运行、训练更新、验证与实验。分数可生成不代表任务已学会。[项目](../chapters/22_project02_walkthrough.md)
