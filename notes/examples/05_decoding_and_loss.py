"""离线实验 05：温度、top-k/top-p、单次采样与分类损失。

运行：python notes/examples/05_decoding_and_loss.py
教学用单行分布，非完整 generate() 实现。
"""

import math
import torch


def nucleus_distribution(probabilities: torch.Tensor, p: float) -> torch.Tensor:
    """对一维已归一化概率，保留首次累计达到 p 的最小降序前缀。"""
    if probabilities.ndim != 1 or probabilities.numel() == 0:
        raise ValueError('probabilities 必须是非空一维张量')
    if not probabilities.is_floating_point():
        raise ValueError('probabilities 必须使用浮点 dtype')
    if not 0 < p <= 1:
        raise ValueError('p 必须位于 (0,1]')
    if not torch.isfinite(probabilities).all() or (probabilities < 0).any():
        raise ValueError('概率应为有限非负值')
    if not torch.isclose(probabilities.sum(), probabilities.new_tensor(1.0)):
        raise ValueError('输入概率必须归一化')
    sorted_probs, indices = probabilities.sort(descending=True)
    cumulative = sorted_probs.cumsum(dim=0)
    threshold = cumulative.new_tensor(p)
    count = min(int(torch.searchsorted(cumulative, threshold).item()) + 1,
                probabilities.numel())
    filtered = torch.zeros_like(probabilities)
    filtered[indices[:count]] = sorted_probs[:count]
    return filtered / filtered.sum()


def main() -> None:
    logits = torch.tensor([2., 1., 0.])
    greedy = logits.argmax().item()
    for temperature in (0.5, 1., 2.):
        probs = torch.softmax(logits / temperature, dim=-1)
        assert probs.argmax().item() == greedy
        print('temperature:', temperature, 'probabilities:', probs.tolist())

    original = torch.tensor([0.45, 0.30, 0.15, 0.10])
    filtered = nucleus_distribution(original, p=0.8)
    assert int((filtered > 0).sum()) == 3  # 0.75 不够，需要跨阈值的第三项。
    assert torch.allclose(filtered, torch.tensor([0.5, 1/3, 1/6, 0.]))
    assert torch.allclose(nucleus_distribution(original.double(), 0.8),
                          filtered.double(), atol=1e-7, rtol=1e-7)
    print('top-p=0.8:', filtered.tolist())
    assert int((nucleus_distribution(original, 0.1) > 0).sum()) == 1
    assert int((nucleus_distribution(original, 1.0) > 0).sum()) == 4

    values, indices = torch.topk(logits, k=2)
    topk_logits = torch.full_like(logits, -torch.inf)
    topk_logits[indices] = values
    topk_probs = torch.softmax(topk_logits, -1)
    generator = torch.Generator().manual_seed(5)
    chosen = torch.multinomial(topk_probs, num_samples=1, generator=generator)
    assert chosen.shape == (1,)
    assert chosen.item() in indices.tolist()
    print('只抽一个 token ID:', chosen.item())

    ce = torch.nn.CrossEntropyLoss()
    loss = ce(torch.zeros(1, 2), torch.tensor([1], dtype=torch.long))
    assert abs(loss.item() - math.log(2)) < 1e-6
    print('两类均匀分布的 CE:', loss.item())
    print('PASS: 温度不改 argmax、nucleus 边界、单次采样、CE')


if __name__ == '__main__':
    main()
