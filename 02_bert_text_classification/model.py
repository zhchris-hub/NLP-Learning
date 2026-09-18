"""Project 01: BERT classifier.

等 Dataset + DataLoader 跑通以后再实现这里。
"""

import torch.nn as nn
from transformers import AutoModel


class BertClassifier(nn.Module):
    def __init__(self, model_name: str, num_labels: int = 2, dropout: float = 0.1, pooling: str = "cls", freeze_bert=False):
        super().__init__()

        self.bert = AutoModel.from_pretrained(model_name)
        hidden_size = self.bert.config.hidden_size

        if freeze_bert:
            for param in self.bert.parameters():
                param.requires_grad = False

        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, num_labels)

        self.pooling = pooling

        if pooling not in {"cls", "mean"}:
            raise ValueError(
                f"Unsupported pooling method: {pooling}"
            )
    def forward(self, input_ids, attention_mask, token_type_ids=None):
        """TODO 2 — Dataset 里程碑完成后再做。

        数据流：
            inputs -> BERT -> last_hidden_state -> [CLS] -> dropout -> classifier

        最终返回 logits，shape 应为 [B, num_labels]。
        """
        outputs = self.bert(
            input_ids = input_ids,
            attention_mask = attention_mask,
            token_type_ids = token_type_ids
        )
        if self.pooling == "cls":
            pooled_vector = outputs.last_hidden_state[:,0,:]

        elif self.pooling == "mean":
            mask = attention_mask.unsqueeze(-1)
            
            mask = mask.type_as(outputs.last_hidden_state)

            masked_hidden = outputs.last_hidden_state * mask
            
            sum_hidden = masked_hidden.sum(dim =1)

            token_count = mask.sum(dim=1).clamp(min=1.0)

            pooled_vector = sum_hidden/token_count

        pooled_vector = self.dropout(pooled_vector)

        logits = self.classifier(pooled_vector)

        return logits
