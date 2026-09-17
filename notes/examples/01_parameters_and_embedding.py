"""离线实验 01：观察参数更新时间，以及 ID -> Embedding 的形状。

运行：python notes/examples/01_parameters_and_embedding.py
仅依赖 PyTorch；不下载模型；所有数据为教学构造。
"""

import torch


def main() -> None:
    # 一维回归：预测 = w*x。Parameter 表示需要学习的参数。
    w = torch.nn.Parameter(torch.tensor(1.0))
    optimizer = torch.optim.SGD([w], lr=0.1)
    x = torch.tensor(2.0)
    target = torch.tensor(3.0)

    optimizer.zero_grad()
    prediction = w * x
    loss = 0.5 * (prediction - target) ** 2
    assert w.item() == 1.0
    print('forward 后:', 'w=', w.item(), 'loss=', loss.item())

    loss.backward()
    assert w.item() == 1.0  # 求出梯度，但未应用更新。
    assert torch.allclose(w.grad, torch.tensor(-2.0))
    print('backward 后:', 'w=', w.item(), 'grad=', w.grad.item())

    optimizer.step()
    assert torch.allclose(w, torch.tensor(1.2))
    print('step 后:', 'w=', w.item())

    # 四行词表，每行三维。第 0 行是本例指定的填充行。
    table = torch.tensor([[0., 0., 0.], [0.2, 0.7, 0.1],
                          [0.8, 0.3, 0.5], [0.4, 0.9, 0.6]])
    embedding = torch.nn.Embedding.from_pretrained(table, freeze=False)
    ids = torch.tensor([[1, 2, 3, 0], [1, 3, 0, 0]], dtype=torch.long)
    hidden = embedding(ids)
    assert ids.shape == (2, 4)
    assert hidden.shape == (2, 4, 3)
    assert torch.equal(hidden[0, 0], hidden[1, 0])

    # one-hot @ table 与 lookup 的结果等价。
    one_hot = torch.nn.functional.one_hot(ids, num_classes=4).float()
    assert torch.allclose(one_hot @ embedding.weight, hidden)
    print('IDs:', ids.shape, '表:', embedding.weight.shape,
          'lookup:', hidden.shape)

    # Linear 存储 weight [out,in]；batch 按行时使用 weight.T。
    torch.manual_seed(7)
    linear = torch.nn.Linear(3, 2)
    features = hidden[:, 0, :]
    logits = linear(features)
    manual = features @ linear.weight.T + linear.bias
    assert logits.shape == (2, 2)
    assert torch.allclose(logits, manual)
    assert sum(p.numel() for p in linear.parameters()) == 8
    print('Linear 输出:', logits.shape)
    print('PASS: 参数更新、Embedding lookup、one-hot 等价、Linear 约定')


if __name__ == '__main__':
    main()
