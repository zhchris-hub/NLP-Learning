"""Lesson 15 — Hugging Face 从零实战。

目标：
1. 加载中文 BERT 的 tokenizer。
2. 观察 tokens / input_ids / attention_mask。
3. 加载预训练 BERT。
4. 完成一次 forward。
5. 观察 last_hidden_state 的形状。

这一版只提供学习骨架，核心代码在课程中亲自补全。
"""


def main():
    text = "我正在学习自然语言处理"

    # TODO 1: 导入并创建 AutoTokenizer
    # TODO 2: 查看 tokenizer 产生的 tokens
    # TODO 3: 得到 input_ids 与 attention_mask
    # TODO 4: 导入并创建 AutoModel
    # TODO 5: 完成一次 forward
    # TODO 6: 打印 last_hidden_state.shape

    print("Lesson 15 skeleton ready.")
    print("Text:", text)


if __name__ == "__main__":
    main()
