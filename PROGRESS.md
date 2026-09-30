# NLP Learning Progress

## 已完成理论主线

- Deep Learning 基础：Forward / Loss / Backprop / Optimizer
- Embedding、Tokenization、Vocabulary、Subword / BPE、Word2Vec
- RNN、LSTM / GRU、Seq2Seq、Traditional Attention
- Q/K/V、Self-Attention、Scaled Dot-Product、Multi-Head Attention
- Transformer Encoder / Decoder、Residual、LayerNorm、FFN
- Causal Mask、Cross-Attention、KV Cache
- BERT：MLM、[CLS] / [SEP]、Segment Embedding、Pretraining / Fine-tuning
- GPT：Decoder-only、Causal LM、Pretraining、SFT、Preference Alignment
- Decoding：Greedy / Sampling / Temperature / Top-k / Top-p
- LLM 工程输入：Prompt、Context Window、Batch、Padding、Attention Mask、`input_ids`
- Semantic Search / RAG：Embedding、Cosine Retriever、Cross-Encoder Reranker、Context、Chat Template
- PEFT / LoRA：低秩适配、target modules、SFT labels、Adapter 保存与重载

## 已完成项目

### 01 — Hugging Face Basics

已完成：
- `AutoTokenizer.from_pretrained`
- `input_ids` / `token_type_ids` / `attention_mask`
- `AutoModel.from_pretrained`
- `model.eval()` / `torch.no_grad()`
- `model(**inputs)`
- `last_hidden_state.shape == [B, T, d]`

### 02 — BERT 中文文本分类

已完成：
- Dataset / DataLoader
- BERT forward
- CLS / Mean Pooling
- Linear classifier
- Cross Entropy
- 手写训练循环
- Accuracy / Precision / Recall / F1
- Freeze BERT vs Full Fine-tuning
- 参数统计与对比

### 03 — Semantic Search / RAG

已完成：
- Sentence Embedding
- NumPy Cosine Retrieval
- Retriever Top-K
- Cross-Encoder Reranker
- Context Construction
- messages / Chat Template
- Qwen Generator
- 最小 RAG 闭环

### 04 — LoRA / PEFT Fine-tuning

已完成：
- 检查 Qwen Attention 权重
- LoRA `W + BA` 与真实 A/B shape 对应
- `LoraConfig` / `get_peft_model`
- Base W 冻结
- Trainable Parameters 从 100% 降到约 0.1093%
- Instruction SFT
- Prompt labels = -100
- Forward / Loss / Backward / AdamW
- 多样本、多 Epoch toy training
- Adapter 保存
- Base + Adapter 重载推理

## 下一主线

### 05 — LLM + RAG Capstone

目标：把前面项目组合成一个可展示系统。

计划能力：

```text
Document Ingest / Chunk
↓
Embedding / Retriever
↓
Optional Cross-Encoder Reranker
↓
Context Builder
↓
Generator / Optional LoRA Adapter
↓
Answer
↓
Offline Evaluation
↓
Simple API
```

## 学习原则

- 本人负责核心 TODO 的实现和解释。
- ChatGPT 负责源码定位、Review、Debug 和必要理论补充。
- 每完成一个里程碑就 commit；完成一个阶段再进入下一个阶段。
- 项目先完成最小闭环，再做工程升级。
