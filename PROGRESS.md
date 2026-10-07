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

- AutoTokenizer / AutoModel
- `input_ids` / `token_type_ids` / `attention_mask`
- `model.eval()` / `torch.no_grad()`
- `model(**inputs)`
- `last_hidden_state [B,T,d]`

### 02 — BERT 中文文本分类

- Dataset / DataLoader
- BERT forward
- CLS / Mean Pooling
- Linear classifier
- Cross Entropy
- 手写训练循环
- Accuracy / Precision / Recall / F1
- Freeze BERT vs Full Fine-tuning

### 03 — Semantic Search / RAG

- Sentence Embedding
- NumPy Cosine Retrieval
- Retriever Top-K
- Cross-Encoder Reranker
- Context Construction
- messages / Chat Template
- Qwen Generator
- 最小 RAG 闭环

### 04 — LoRA / PEFT Fine-tuning

- LoRA `W + BA`
- LoraConfig / get_peft_model
- Base W 冻结
- Trainable Parameters 约 0.1093%
- Instruction SFT
- Prompt labels = -100
- Forward / Loss / Backward / AdamW
- Adapter 保存与重载推理

### 05 — LLM + RAG Capstone

状态：✅ 完成

完整链路：

```text
Documents
→ Chunking + Metadata
→ chunks.jsonl
→ Embeddings
→ embeddings.npy
→ Cosine Retriever
→ Cross-Encoder Reranker
→ Context Builder
→ Qwen Generator
→ Answer + Sources
→ Retrieval / Answer Evaluation
→ Error Analysis
→ FastAPI /ask
```

真实教学集评测：

```text
Retrieval Hit@K: 5 / 5 = 1.0
Answer Pass Rate: 4 / 5 = 0.8
```

其中 1 个 Answer fail 是严格关键词匹配导致的 false negative：模型语义上正确表达“没有明确规定 / 无法给出”，但没有逐字出现预设关键词“资料不足”。

## 当前阶段：系统复习

接下来不急着继续扩功能，先沿调用链复习并做到：

1. 能从输入到输出解释每个模块负责什么；
2. 能说清核心数据结构与 Tensor / ndarray shape；
3. 能解释 Retriever 与 Reranker 为什么分开；
4. 能解释 Chat Template、Tokenizer、Generate、Prompt slicing；
5. 能解释 LoRA 为什么参数少、训练的到底是什么；
6. 能解释 Evaluation 为什么要拆 Retrieval 与 Answer；
7. 能解释 FastAPI 为什么只是网络包装层，不属于 RAG 算法本身。

## 学习原则

- 本人负责核心实现与解释。
- ChatGPT 负责源码定位、Review、Debug 和必要理论补充。
- 每完成一个里程碑就 commit。
- 项目先完成最小闭环，再做工程升级。
- 复习阶段优先主动回忆，不以“看懂代码”代替“能自己解释”。
