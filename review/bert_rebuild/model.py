"""BERT 重建 · 第二关：自己实现 BertClassifier（先做 CLS Pooling）。

这一关只练模型前向：
batch [B, T]
    -> BERT
    -> last_hidden_state [B, T, H]
    -> 取 [CLS]
    -> [B, H]
    -> Dropout
    -> Linear
    -> logits [B, num_labels]

暂时不写 loss / backward / optimizer。
"""

import torch.nn as nn
from transformers import AutoModel


class BertClassifier(nn.Module):
    """BERT Encoder + CLS Pooling + Linear 分类头。"""

    def __init__(
        self,
        model_name,
        num_labels=2,
        dropout=0.1,
    ):
        super().__init__()

        # TODO 1：
        # 1. 用 AutoModel.from_pretrained(...) 加载 BERT Encoder，
        #    保存为 self.bert。
        # 2. 从 self.bert.config 中读取 hidden_size，
        #    不要把 768 直接写死。
        # 3. 创建 Dropout，保存为 self.dropout。
        # 4. 创建 Linear(hidden_size -> num_labels)，保存为 self.classifier。
        #
        # 完成后删除下面这一行。
        raise NotImplementedError(
            "TODO 1：在 __init__ 中创建 BERT、Dropout 和 Linear 分类头。"
        )

    def forward(
        self,
        input_ids,
        attention_mask,
        token_type_ids=None,
    ):
        """完成一次分类前向传播。

        输入：
            input_ids:       Tensor [B, T]
            attention_mask:  Tensor [B, T]
            token_type_ids:  Tensor [B, T] 或 None

        输出：
            logits: Tensor [B, num_labels]

        本关只做 CLS Pooling：
            last_hidden_state [B, T, H]
                    ↓ 取第 0 个 token
            cls_vector        [B, H]
                    ↓ Dropout
                    ↓ Linear
            logits            [B, num_labels]
        """

        # TODO 2：
        # 调用 self.bert(...) 做一次 Forward。
        # 把 input_ids / attention_mask / token_type_ids 传进去。
        #
        # 得到的 outputs 不是普通 Tensor；
        # 本关需要从中取得 outputs.last_hidden_state。
        raise NotImplementedError(
            "TODO 2：调用 BERT，并从 last_hidden_state 中完成 CLS Pooling。"
        )

        # TODO 3：
        # 从 last_hidden_state 中取所有样本的第 0 个 token：
        # [B, T, H] -> [B, H]
        #
        # TODO 4：
        # cls_vector -> Dropout -> Linear -> logits
        #
        # 最后 return logits。
