# 图解索引：九张可直接阅读的 SVG

[返回笔记目录](../README.md)

这些是本次原创的原理示意图，不是论文截图，也不是实际模型训练结果。SVG 不依赖外部图片服务，可在 GitHub Markdown 或支持 SVG 的浏览器中阅读；中文显示使用系统字体，不随仓库附带字体文件。章节内另有 Mermaid 调用链图，二者相互补充。

## 01｜编号怎样变成特征向量

![从Token ID到Embedding的形状](01_embedding_shapes.svg)

最重要的对比是参数表 `[V_size,d]` 与本次激活 `[B,T,d]`：前者按词表索引，后者按样本和位置排列。[对应第03章](../chapters/03_embedding.md)

## 02｜RNN 时间步与优化步骤

![参数共享与隐藏状态递推](02_parameters_states.svg)

同一个参数集合被反复使用；状态可以变化而参数不更新。backward 得到梯度，step 才应用更新。[第01章](../chapters/01_neural_networks.md) / [第05章](../chapters/05_rnn.md)

## 03｜LSTM 的三个控制角色

![LSTM保留写入读出](03_lstm_routes.svg)

图中保留旧 cell、写入候选、读出 hidden 是分开的通路。门值是当前输入计算出的激活，输出抑制不等于 cell 被删除。[第06章](../chapters/06_lstm_gru.md)

## 04｜QK 转置为什么得到位置配对

![注意力矩阵轴与Value聚合](04_attention_matrix.svg)

QKᵀ 的行列是 query/key 位置；乘 V 后最后一轴才回到内容特征。完整数值手算在[第09章](../chapters/09_qkv_matrix.md)。

## 05｜一个 Block 的两条残差

![Post-LN Encoder Block](05_transformer_block.svg)

不要把第二条残差误接到最初 embedding。它加当前子层输入 U。图中省略 Dropout，采用 Post-LN，Pre-LN 是另一种排列。[第11章](../chapters/11_transformer_block.md)

## 06｜深度不是生成长度

![网络深度与生成轮次分离](06_depth_vs_generation.svg)

横向通过所有层，纵向开始下一生成轮次。每一轮复用同一模型，不是动态增添新 Block。[第12章](../chapters/12_encoder_decoder.md)

## 07｜为什么缓存旧 K/V 而非旧问题

![KV缓存增量读取](07_kv_cache.svg)

旧 Q 在相同条件下也可不变；不常缓存它，是因为新一步通常只需要新的 query。缓存必须按层管理并满足前缀/参数/位置等条件。[第13章](../chapters/13_kv_cache.md)

## 08｜四种 Mask 分开看

![输入MASK因果PAD与Loss屏蔽](08_mask_roles.svg)

输入替换、连接可见性和损失位置是不同层次。Prompt 不计 loss 时依然可以被回答位置读取。[第18章](../chapters/18_llm_inputs.md)

## 09｜分类项目的数据类型全景

![Dataset到BERT分类和Loss](09_project_pipeline.svg)

特别注意 labels 从 batch 分流给 loss；当前自定义 forward 不接收 labels。图中训练环节是待完成目标，不能把它当已运行实验。[第22章](../chapters/22_project02_walkthrough.md)
