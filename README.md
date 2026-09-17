# NLP-Learning

这是一个从 NLP / LLM 理论走向真实工程实践的长期学习仓库。

当前学习方式已经切换为：**Project-Driven + Source-Driven（项目驱动 + 源码驱动）**。

## 详细学习笔记

**[进入 NLP 学习笔记总目录 →](notes/README.md)**

按知识重编的24章复习笔记，覆盖神经网络、Embedding、RNN/LSTM/GRU、Attention、Transformer、BERT/GPT、训练与解码，并连接已经学习的 Python / Hugging Face / BERT 分类项目代码。含公式与数值推导、56条疑问辨析、36道综合自测、9张原创SVG图、章节流程图及5个离线小实验。

[图解画廊](notes/figures/README.md) · [公式与Shape速查](notes/appendices/formulas_and_shapes.md) · [疑问索引](notes/appendices/misconceptions.md) · [离线实验](notes/examples/README.md)

笔记与项目源码分开维护；已讲理论不等于项目已经训练完成。具体范围与验证情况见笔记首页。

## 学习原则

- 先跑通完整链路，再沿调用链拆黑盒。
- 真实官方实现优先于教程玩具代码。
- 学习代码由本人亲自实现；仓库中的 TODO 才是主要训练区。
- ChatGPT 负责搭骨架、指出源码入口、Code Review、Debug 和补理论。
- “代码存在于仓库”不等于“已经掌握”。每个阶段都必须能独立解释数据流和关键 Tensor shape。

## 当前状态

- `01_huggingface_basics/`：Hugging Face / BERT warm-up，已完成第一次真实 forward。
- **当前主线：`02_bert_text_classification/`**。
- 后续项目已经提前搭好骨架，但不要并行开工。

## Repository Structure

```text
NLP-Learning/
├── README.md
├── PROGRESS.md
├── PROJECT_ROADMAP.md
├── requirements.txt
├── notes/
│   ├── README.md
│   ├── chapters/
│   ├── appendices/
│   ├── figures/
│   └── examples/
├── 01_huggingface_basics/
│   └── first_bert.py
├── 02_bert_text_classification/
├── 03_semantic_search_rag/
├── 04_lora_peft_finetuning/
└── 05_llm_rag_capstone/
```

先读 `PROJECT_ROADMAP.md`，然后只进入当前激活项目的 `README.md`；复习理论或查询语法时打开 `notes/README.md`。
