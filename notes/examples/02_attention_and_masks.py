"""离线实验 02：手算 Attention、因果/PAD mask 与多头 reshape。

运行：python notes/examples/02_attention_and_masks.py
这些是构造的数值，不是训练模型的注意力解释。
"""

import math
import torch


def main() -> None:
    q = torch.tensor([[1., 0.], [0., 1.], [1., 1.]])
    k = q.clone()
    v = torch.tensor([[1., 10.], [2., 20.], [3., 30.]])
    scores = q @ k.T / math.sqrt(2)
    weights = torch.softmax(scores, dim=-1)
    output = weights @ v
    assert weights.shape == (3, 3)
    assert output.shape == (3, 2)
    assert torch.allclose(weights.sum(-1), torch.ones(3))
    assert torch.allclose(output[0], torch.tensor([2., 20.]))
    print('scores:\n', scores)
    print('weights:\n', weights)
    print('output:\n', output)

    # True 在这个自定义布尔矩阵里表示允许；不是所有库 API 都如此。
    allowed = torch.ones(3, 3, dtype=torch.bool).tril()
    causal_weights = torch.softmax(scores.masked_fill(~allowed, -torch.inf), -1)
    assert torch.equal(causal_weights.triu(1), torch.zeros(3, 3))
    assert torch.allclose(causal_weights[0], torch.tensor([1., 0., 0.]))
    print('causal weights:\n', causal_weights)

    # 三个有效位置与一个 PAD，组合因果与 key 有效性约束。
    valid_keys = torch.tensor([True, True, True, False])
    causal = torch.ones(4, 4, dtype=torch.bool).tril()
    combined = causal & valid_keys.unsqueeze(0)
    scores4 = torch.zeros(4, 4)
    weights4 = torch.softmax(scores4.masked_fill(~combined, -torch.inf), -1)
    assert torch.isfinite(weights4).all()
    assert torch.equal(weights4[:, 3], torch.zeros(4))
    print('causal + PAD allowed:\n', combined.int())
    # 第 3 行是 PAD query，其聚合结果不一定为 0；任务需正确忽略。

    # 多头：B=2,T=5,d=12，3 个头各 4 维。
    x = torch.arange(2 * 5 * 12).reshape(2, 5, 12).float()
    heads = x.reshape(2, 5, 3, 4).transpose(1, 2)
    merged = heads.transpose(1, 2).reshape(2, 5, 12)
    assert heads.shape == (2, 3, 5, 4)
    assert torch.equal(merged, x)
    print('拆头:', heads.shape, '合并:', merged.shape)
    print('PASS: 逐行归一化、加权和、因果/PAD mask、多头轴')


if __name__ == '__main__':
    main()
