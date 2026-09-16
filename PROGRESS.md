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

## 已完成工程热身

### 01 — Hugging Face Basics

已完成：
- `AutoTokenizer.from_pretrained`
- `tokenize()` 与完整 tokenizer call
- `input_ids` / `token_type_ids` / `attention_mask`
- `AutoModel.from_pretrained`
- `model.eval()` / `torch.no_grad()`
- `model(**inputs)`
- `last_hidden_state.shape == [B, T, d]`

## 当前主线

### 02 — BERT 中文文本分类器

目标：不用 `Trainer`，自己完成完整 Fine-tuning 链路。

当前里程碑：
1. 实现 `TextClassificationDataset.__getitem__`
2. 用 DataLoader 拿到第一个 batch 并解释 shape
3. 实现 `BertClassifier.forward`
4. 跑通单个 batch forward
5. 自己写训练循环
6. 自己写验证与 Accuracy / Precision / Recall / F1
7. 做 CLS Pooling vs Mean Pooling
8. 做 Freeze BERT vs Full Fine-tuning

## 后续项目

- 03 — Semantic Search / RAG
- 04 — LoRA / PEFT Fine-tuning
- 05 — LLM + RAG Capstone

## 学习原则

- 本人负责核心 TODO 的实现和解释。
- ChatGPT 负责源码定位、Review、Debug 和必要理论补充。
- 每完成一个里程碑就 commit；完成一个阶段再进入下一个阶段。
