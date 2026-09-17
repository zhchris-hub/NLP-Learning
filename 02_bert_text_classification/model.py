"""Project 01: BERT classifier.

等 Dataset + DataLoader 跑通以后再实现这里。
"""

import torch.nn as nn
from transformers import AutoModel


class BertClassifier(nn.Module):
    def __init__(self, model_name: str, num_labels: int = 2, dropout: float = 0.1):
        super().__init__()

        self.bert = AutoModel.from_pretrained(model_name)
        hidden_size = self.bert.config.hidden_size

        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, num_labels)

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

        cls_vector = outputs.last_hidden_state[:,0,:]

        cls_vector = self.dropout(cls_vector)

        logits = self.classifier(cls_vector)

        return logits
