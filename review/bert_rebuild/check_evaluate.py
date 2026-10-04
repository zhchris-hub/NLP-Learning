"""BERT 重建 · 第五关检查入口。

这里不用训练真实 BERT。
为了专门检查 Evaluation 逻辑，使用一个固定输出的 ToyClassifier。

目标验证：
model.eval()
-> no_grad
-> logits
-> argmax
-> 汇总多个 batch
-> accuracy / precision / recall / f1
"""

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from evaluate import evaluate


class ToyDataset(Dataset):
    def __init__(self):
        self.labels = [1, 0, 1, 0, 1]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        # 让 input_ids 第一列保存样本 index，
        # ToyClassifier 会根据它返回固定 logits。
        return {
            "input_ids": torch.tensor([index, 0], dtype=torch.long),
            "attention_mask": torch.tensor([1, 1], dtype=torch.long),
            "token_type_ids": torch.tensor([0, 0], dtype=torch.long),
            "labels": torch.tensor(
                self.labels[index],
                dtype=torch.long,
            ),
        }


class ToyClassifier(nn.Module):
    def __init__(self):
        super().__init__()

        # 每个样本 index 对应一个固定二分类 logits。
        # 最终预测：
        # index 0 -> 1
        # index 1 -> 0
        # index 2 -> 0
        # index 3 -> 0
        # index 4 -> 1
        self.register_buffer(
            "fixed_logits",
            torch.tensor(
                [
                    [0.1, 0.9],
                    [0.8, 0.2],
                    [0.7, 0.3],
                    [0.9, 0.1],
                    [0.2, 0.8],
                ],
                dtype=torch.float32,
            ),
        )

    def forward(
        self,
        input_ids,
        attention_mask,
        token_type_ids=None,
    ):
        indices = input_ids[:, 0]
        return self.fixed_logits[indices]


def main():
    dataset = ToyDataset()

    # batch_size=2：
    # 验证 evaluate() 真的能跨多个 batch 汇总结果。
    dataloader = DataLoader(
        dataset,
        batch_size=2,
        shuffle=False,
    )

    model = ToyClassifier()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    model.to(device)

    metrics = evaluate(
        model,
        dataloader,
        device,
    )

    print("metrics:")
    for name, value in metrics.items():
        print(name, value)

    expected = {
        "accuracy": 0.8,
        "precision": 1.0,
        "recall": 2 / 3,
        "f1": 0.8,
    }

    assert set(metrics.keys()) == set(expected.keys()), (
        "返回 dict 必须包含 accuracy / precision / recall / f1。"
    )

    for key, expected_value in expected.items():
        actual = float(metrics[key])

        assert abs(actual - expected_value) < 1e-6, (
            f"{key} 错误：期望 {expected_value}，实际 {actual}"
        )

    assert model.training is False, (
        "evaluate() 应调用 model.eval()。"
    )

    print(
        "\nPASS：Evaluation 已正确完成多 batch 汇总、"
        "argmax 和四项分类指标计算。"
    )

    print(
        "下一步：把 Dataset / Model / Train / Evaluation "
        "串进最终 main()，完成 BERT 重建。"
    )


if __name__ == "__main__":
    main()
