# NLP Learning Progress

## 已完成理论主线
- Deep Learning 基础复习：Forward / Loss / Backprop / Optimizer
- Embedding：Token ID、Embedding Matrix、Parameter vs Activation
- Tokenization / Vocabulary / Subword / BPE
- Word2Vec：CBOW / Skip-Gram / Negative Sampling
- RNN
- LSTM / GRU
- Seq2Seq
- Traditional Attention
- Q/K/V、Self-Attention、Scaled Dot-Product、Multi-Head Attention
- Transformer Encoder / Decoder / Residual / LayerNorm / FFN
- Causal Mask、Cross-Attention、KV Cache
- BERT：Encoder-only、MLM、[CLS] / [SEP] / Segment Embedding、Pretraining / Fine-tuning
- GPT：Decoder-only、Causal LM、Pretraining、SFT / Instruction Tuning、Preference Alignment
- Decoding：Greedy / Sampling / Temperature / Top-k / Top-p
- LLM 工程输入：Prompt、Context Window、Batch、Padding、Attention Mask、`input_ids`

## 当前阶段
**Lesson 15 — Hugging Face 从零实战**

当前要完成：
1. 安装并认识 `transformers` 与 PyTorch
2. 使用 `AutoTokenizer`
3. 观察 tokens / `input_ids` / `attention_mask`
4. 使用 `AutoModel` 加载中文 BERT
5. 完成一次 forward
6. 观察 `last_hidden_state` 的 `[B, T, d]` 形状
7. 将真实 Tensor 与前面理论逐项对应

## 学习原则
- 学习代码由本人亲自理解和敲写为主。
- ChatGPT 负责讲解、Code Review、Debug；明确授权后才直接修改代码。
- “代码存在于仓库”不等于“已经掌握”。
- 每个阶段结束时，应能脱离代码解释完整数据流。

## 下一阶段预览
- Hugging Face 模型输出与 Config
- BERT 文本分类
- Fine-tuning 训练循环
- 完整中文 NLP 项目
