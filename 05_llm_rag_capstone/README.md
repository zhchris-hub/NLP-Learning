# Project 04 — LLM + RAG Capstone

**状态：文档入库与向量索引已完成；当前进入在线 `RAGPipeline`（先实现 Retriever）。**

项目目标：做一个面向自己学习资料的知识库问答系统。它能读取文档、
检索片段、组织证据并回答；最后用独立评测集检查结果，再提供简单 API。
这不是把旧 RAG 再抄一遍：本次重点是文档来源、离线构建、持久化、评估和模块接口。

## 1. 整个项目有两条流程

```text
离线构建（资料变动时重建）
原始文档 -> 文本片段 + 来源 -> Embedding -> 保存片段与向量索引

在线问答（每次提问）
Query -> 读取已有索引 -> Retriever -> 可选 Reranker
      -> Context + 来源 -> Generator -> Answer + Sources
```

第一阶段只实现离线构建的前半段，**还不生成 Embedding 或向量索引**。
旧项目的 Encoder / Retriever / Reranker / Generator 后面会按新接口复用，
不再要求重复默写所有旧代码；BERT 分类器也不是这条 RAG 链必须加载的模型。

## 2. 分四段交付，不把一个函数拆成一关

| 阶段 | 一次完成的范围 | 验收产物 |
|---|---|---|
| 1：文档入库（已完成） | 读取 TXT/MD、重叠切块、记录来源、保存 | `data/processed/chunks.jsonl` |
| 2：检索与生成（当前） | 持久化向量已完成；当前实现 Retriever -> Reranker -> Context -> Generator | 可运行的在线问答链 |
| 3：评估与诊断 | 固定问题集、已标注证据、不可回答问题、错误案例 | 召回结果、答案依据检查、耗时记录 |
| 4：服务与整理 | 简单 API、配置、日志、README | 可调用、可复现的系统 |

检索评测与生成评测分开；开发用例和最终测试用例分开。
不把“回答带来源”直接当成“回答受到来源支持”，后者需要评估。
LoRA 是可选实验，已有四条 toy 数据训练的 Adapter 不能直接当成效果升级。
PDF、向量数据库、复杂 Agent、大规模训练暂不加入第一版；后面依据需要再选择。
这些是项目范围决策，不是说相关技术没有价值。

## 3. 当前目录与状态

```text
05_llm_rag_capstone/
├── README.md            # 本文件：整体路线 + 当前接口
├── config.py            # 已写好：路径、chunk_size、overlap
├── ingest.py            # 你实现：三个核心函数
├── build_kb.py          # 已写好：读取 -> 切块 -> 保存 的总入口
├── check_ingest.py      # 已写好：离线验收
├── data/
│   ├── raw/             # 两份 UTF-8 教学文档，可保留子目录
│   └── processed/       # 运行后生成，已加入本目录 .gitignore
├── pipeline.py          # 原有占位，阶段 2 再实现
├── evaluate.py          # 原有占位，阶段 3 再实现
├── app.py               # 原有占位，阶段 4 再实现
└── requirements.txt     # 原有后续阶段依赖，当前不用安装
```

旧的三个占位文件没有被冒充成已实现功能；第一阶段不运行它们。
`data/raw/` 中的“星河学习室”规则是明确标注的虚构测试资料，不是真实学校规定，
也不是用户的个人日程。现在先用这些受控文本验证流程，后面再放自己的资料。

## 4. 第一阶段的三个函数

### `load_documents(input_dir)`：文件夹 -> 文档列表

返回类型 `list[dict]`；每一项仍是整篇文档：

```python
{"source": "demo_lab/booking.md", "text": "整篇文档的文字..."}
```

递归读取 `.txt` / `.md`，后缀不区分大小写。用 `utf-8-sig` 读取，兼容 UTF-8 BOM；
普通文本的 Windows 换行在读取后规范化为 `\n`。跳过全文空白的文件，
其他文本不做 `strip()`。按相对路径字符串排序，使用 `/` 作为来源路径分隔符。
目录不存在、传入文件、解码失败时应明确报错；不是“读不到就返回空列表”。
本阶段面向受信任的本地目录，不是安全隔离的上传服务，不处理符号链接文件。

### `chunk_document(document, chunk_size=300, chunk_overlap=60)`：文档 -> 片段列表

第一版采用**固定字符窗口**，不做模型分词：

```text
start = 0
每块最多 chunk_size 个字符
每次前进 chunk_size - chunk_overlap 个字符
到达文末立即结束
```

字符数按 Python 字符串的 `len()` / 切片位置计算，不是字节数，也不是 token 数。
默认 `size=300, overlap=60` 是教学基线，不是最优配置或模型上下文长度。
后续接模型时还要单独检查 tokenizer 的长度限制。

用 12 个字符演示 `size=5, overlap=2`：

```text
原文：ABCDEFGHIJKL
第 0 块：[0:5]   ABCDE
第 1 块：[3:8]   DEFGH
第 2 块：[6:11]  GHIJK
第 3 块：[9:12]  JKL
```

每个片段必须带这些字段：

```python
{
    "chunk_id": "demo.txt::0",
    "source": "demo.txt",
    "chunk_index": 0,
    "start_char": 0,
    "end_char": 5,
    "text": "ABCDE"
}
```

`start_char` 包含，`end_char` 不包含；必须满足：

```text
chunk["text"] == document["text"][start_char:end_char]
```

这些是**读取后文本**的字符位置，不是原文件字节偏移、PDF 页码或 tokenizer 下标。
片段不要 `strip()`，否则位置会失真。全文只有空白返回 `[]`。
要求 `chunk_size > 0`，`0 <= chunk_overlap < chunk_size`，不合法抛 `ValueError`。
最后一块可短于设定长度，不允许漏尾部或到达末尾后再重复生成一块。

`chunk_id` 由相对路径 + 文档内编号组成。相同输入与配置时可重复生成相同 ID；
它不是永久内容指纹。原文或切块配置变化后，应重建片段和对应向量索引，不能混用旧向量。
后续检索中的数组下标只是行号，不等于 `chunk_id`。

### `save_chunks(chunks, output_path)`：片段列表 -> JSONL

创建父目录；每行写一个 JSON 对象，中文可直接读；覆盖本次生成文件，不累积旧副本。
空列表生成空文件；返回 `None`。JSONL 不是把整个列表写成一个 JSON 数组。

## 5. 怎样开始

不用额外模型、GPU 或新第三方依赖。先在 `ingest.py` 实现三个函数；
输入输出约定、处理顺序与可查询的 API 都写在各函数的注释里。
没有放完整参考答案，允许查官方 API 或旧项目的文件读取代码。

从仓库根目录运行离线检查：

```powershell
python .\05_llm_rag_capstone\check_ingest.py
```

全部通过时，unittest 的结尾会显示 `OK`。骨架未填时出现 `NotImplementedError` 是预期行为。
检查覆盖：TXT/MD 过滤、嵌套目录、BOM/换行、空白文件、错误路径、字符范围、
重叠、短文档、文末边界、不同来源 ID、输入不被改写、JSONL 格式、重复运行不追加。
它不检查检索质量，也不证明生产环境安全；无需修改检测文件去迎合错误输出。

再处理附带的两份教学文档：

```powershell
python .\05_llm_rag_capstone\build_kb.py
```

最终打开 `05_llm_rag_capstone/data/processed/chunks.jsonl`，对照原文看几个片段。
这个文件尚不是“可以问答的完整知识库”，只是第二阶段索引构建的输入。
`build_kb.py` 会覆盖自己的输出文件，不会改写 `data/raw/` 原始文档。

## 6. API 参考与本轮范围

- Python pathlib：https://docs.python.org/3/library/pathlib.html
- Python json：https://docs.python.org/3/library/json.html
- Python unittest：https://docs.python.org/3/library/unittest.html

范围只包括当前文件目录内的第一阶段基底；`review/`、旧 BERT / RAG / LoRA 均保持不变。
第一阶段完成后，再接入“保存向量 -> 读取索引 -> 检索 -> 来源返回”，不额外开第三遍总复习。
