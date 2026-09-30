# NLP-Learning

这是一个从 NLP / LLM 理论走向真实工程实践的长期学习仓库。

当前学习方式：**Project-Driven + Source-Driven（项目驱动 + 源码驱动）**。

## 详细学习笔记

**[进入 NLP 学习笔记总目录 →](notes/README.md)**

按知识重编的复习笔记覆盖神经网络、Embedding、RNN/LSTM/GRU、Attention、Transformer、BERT/GPT、训练与解码，并连接 Python / Hugging Face 与项目代码。

笔记与项目源码分开维护；“理论讲过”不等于“项目已经跑通”，项目状态以各目录 README 和 `PROJECT_ROADMAP.md` 为准。

## 学习原则

- 先跑通完整链路，再沿调用链拆黑盒。
- 真实实现优先于只会调用封装 API。
- 学习代码尽量亲手实现；完成后再做 Review 和整理。
- “代码存在于仓库”不等于“已经掌握”，每个阶段都要能解释数据流、关键 Tensor shape 和参数更新方式。

## 当前状态

```text
01 Hugging Face / BERT Basics          ✅ 完成基础 warm-up
02 BERT 中文文本分类                    ✅ 完成
03 Semantic Search / RAG               ✅ 完成
04 LoRA / PEFT Fine-tuning             ✅ 完成
05 LLM + RAG Capstone                  ← 下一主线
```

## Repository Structure

```text
NLP-Learning/
├── README.md
├── PROGRESS.md
├── PROJECT_ROADMAP.md
├── requirements.txt
├── notes/
├── 01_huggingface_basics/
├── 02_bert_text_classification/
├── 03_semantic_search_rag/
├── 04_lora_peft_finetuning/
└── 05_llm_rag_capstone/
```

复习已有项目时先读对应目录的 README；继续主线时先读 `PROJECT_ROADMAP.md`。
