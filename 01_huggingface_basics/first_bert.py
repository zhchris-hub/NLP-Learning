from transformers import AutoTokenizer, AutoModel
import torch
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

    model_name = "google-bert/bert-base-chinese"
    
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    # 观察基础分词
    tokens = tokenizer.tokenize(text)
    print("tokens:", tokens)

    # 构造真正模型输入
    inputs = tokenizer(text, return_tensors='pt')
    
    print("input:", inputs)
    print("input keys:", inputs.keys())
    print("input_ids:", inputs["input_ids"])
    print("attention_mask:", inputs["attention_mask"])

    # 把ID再转成token 观察特殊token
    input_tokens = tokenizer.convert_ids_to_tokens(
        inputs["input_ids"][0]
    )

    print("Model input tokens:", input_tokens)

    # 加载bert
    model = AutoModel.from_pretrained(model_name)
    model.eval()

    # Forward
    with torch.no_grad():
        outputs = model(**inputs)
    
    print(
        "Last hidden state shapes:",
        outputs.last_hidden_state.shape
    )

if __name__ == "__main__":
    main()
