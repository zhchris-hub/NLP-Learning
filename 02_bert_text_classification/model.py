"""Project 01: BERT classifier.

模型主线：
inputs [B, T]
    -> BERT
    -> last_hidden_state [B, T, 768]
    -> Pooling
    -> sentence vector [B, 768]
    -> Dropout
    -> Linear
    -> logits [B, num_labels]
"""

import torch.nn as nn
from transformers import AutoModel


class BertClassifier(nn.Module):
    """在预训练 BERT 上增加一个简单的文本分类头。"""

    def __init__(
        self,
        model_name: str,
        num_labels: int = 2,
        dropout: float = 0.1,
        pooling: str = "cls",
        freeze_bert: bool = False,
    ):
        super().__init__()

        # 加载预训练 BERT。本项目使用的是 BertModel 本体，
        # 不直接使用预训练阶段的 MLM / NSP task head。
        self.bert = AutoModel.from_pretrained(model_name)
        hidden_size = self.bert.config.hidden_size

        # Freeze BERT 实验：
        # requires_grad=False 后，BERT 仍然执行 forward，
        # 但这些参数不再参与梯度更新。
        if freeze_bert:
            for param in self.bert.parameters():
                param.requires_grad = False

        self.dropout = nn.Dropout(dropout)

        # bert-base-chinese 的 hidden_size=768。
        # 二分类时 Linear(768, 2)：
        # weight 参数量 = 768 * 2 = 1536
        # bias 参数量   = 2
        # 总计          = 1538
        self.classifier = nn.Linear(hidden_size, num_labels)

        # 支持两个学习实验：
        # "cls"  -> 取第 0 个 token（[CLS]）的表示；
        # "mean" -> 对所有 attention_mask=1 的 token 做平均。
        self.pooling = pooling

        if pooling not in {"cls", "mean"}:
            raise ValueError(
                f"Unsupported pooling method: {pooling}"
            )

    def forward(
        self,
        input_ids,
        attention_mask,
        token_type_ids=None,
    ):
        """完成一次前向传播并返回 logits。

        输入 shape：
            input_ids:       [B, T]
            attention_mask:  [B, T]
            token_type_ids:  [B, T]

        输出：
            logits: [B, num_labels]
        """
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )

        # BERT 最后一层每个 token 都有一个 contextual representation：
        # [B, T, hidden_size]，本项目 hidden_size=768。
        if self.pooling == "cls":
            # 取第 0 个 token，也就是 [CLS] 的表示：
            # [B, T, 768] -> [B, 768]
            pooled_vector = outputs.last_hidden_state[:, 0, :]

        elif self.pooling == "mean":
            # attention_mask 原始 shape：[B, T]
            # unsqueeze(-1) 后：[B, T, 1]
            # 这样可以通过 broadcasting 对每个 token 的 768 个维度
            # 同时乘 1（保留）或乘 0（清除 PAD）。
            mask = attention_mask.unsqueeze(-1)

            # attention_mask 通常是整数类型；
            # 转成和 hidden state 一样的 dtype，便于后续相乘和求平均。
            mask = mask.type_as(outputs.last_hidden_state)

            # 有效 token * 1，PAD * 0。
            masked_hidden = outputs.last_hidden_state * mask

            # 沿 token 维求和：
            # [B, T, 768] -> [B, 768]
            sum_hidden = masked_hidden.sum(dim=1)

            # 统计每句话有效 token 数量：
            # [B, T, 1] -> [B, 1]
            # clamp 防止极端情况下除以 0。
            token_count = mask.sum(dim=1).clamp(min=1.0)

            # 每句话分别除以自己的有效 token 数：
            # [B, 768] / [B, 1] -> [B, 768]
            pooled_vector = sum_hidden / token_count

        # Pooling 后已经得到 sentence-level representation。
        pooled_vector = self.dropout(pooled_vector)

        # Linear(hidden_size -> num_labels) 得到原始分类分数 logits。
        # 这里不手动做 Softmax，因为训练时 CrossEntropyLoss 直接接 logits。
        logits = self.classifier(pooled_vector)

        return logits
