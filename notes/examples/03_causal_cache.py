"""离线实验 03：两层微型因果网络，比较重算前缀与 KV 增量计算。

运行：python notes/examples/03_causal_cache.py
它不是训练好的 GPT，不输出文字，不测试性能。目的只是在固定权重、
固定旧位置输入、无 Dropout 的条件下，验证因果缓存计算的一致性。
"""

import math
import torch
from torch import nn


class TinyCausalBlock(nn.Module):
    def __init__(self, width: int = 8):
        super().__init__()
        self.q = nn.Linear(width, width)
        self.k = nn.Linear(width, width)
        self.v = nn.Linear(width, width)
        self.proj = nn.Linear(width, width)
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)
        self.ffn = nn.Sequential(nn.Linear(width, 16), nn.GELU(), nn.Linear(16, width))

    def forward(self, x, past=None):
        # x: [B,T_new,d]。本步可以只包含一个新位置。
        query = self.q(x)
        new_key = self.k(x)
        new_value = self.v(x)
        if past is None:
            key, value = new_key, new_value
            past_length = 0
        else:
            old_key, old_value = past
            past_length = old_key.shape[1]
            key = torch.cat([old_key, new_key], dim=1)
            value = torch.cat([old_value, new_value], dim=1)

        # 带 offset 的因果 mask：新 query 的绝对位置从 past_length 开始。
        query_positions = torch.arange(past_length, past_length + x.shape[1])
        key_positions = torch.arange(key.shape[1])
        allowed = key_positions.unsqueeze(0) <= query_positions.unsqueeze(1)
        scores = query @ key.transpose(-1, -2) / math.sqrt(query.shape[-1])
        weights = torch.softmax(scores.masked_fill(~allowed, -torch.inf), dim=-1)
        x = self.norm1(x + self.proj(weights @ value))
        x = self.norm2(x + self.ffn(x))
        return x, (key, value)


def run_stack(layers, x, caches=None):
    updated = []
    for index, layer in enumerate(layers):
        old_cache = None if caches is None else caches[index]
        x, cache = layer(x, old_cache)
        updated.append(cache)
    return x, updated


def main() -> None:
    torch.manual_seed(11)
    layers = nn.ModuleList([TinyCausalBlock(), TinyCausalBlock()]).eval()
    # 这些输入可理解为已加入固定位置特征的隐藏向量。
    x = torch.randn(1, 6, 8)
    caches = None
    outputs = []
    with torch.no_grad():
        for t in range(x.shape[1]):
            # 本轮从头重算完整前缀，供对照。
            full, full_caches = run_stack(layers, x[:, :t + 1, :])
            # 只算新位置，读取每层历史缓存。
            step, caches = run_stack(layers, x[:, t:t + 1, :], caches)
            assert torch.allclose(step, full[:, -1:, :], atol=1e-5, rtol=1e-5)
            for cached, reference in zip(caches, full_caches):
                assert torch.allclose(cached[0], reference[0], atol=1e-5, rtol=1e-5)
                assert torch.allclose(cached[1], reference[1], atol=1e-5, rtol=1e-5)
            outputs.append(step)
            print('prefix length:', t + 1, 'max error:',
                  (step - full[:, -1:, :]).abs().max().item())

        all_full, _ = run_stack(layers, x)
        assert torch.allclose(torch.cat(outputs, dim=1), all_full, atol=1e-5, rtol=1e-5)
        # 追加未来位置不改变旧因果位置；这也是旧 Q 可以固定的基础。
        short, _ = run_stack(layers, x[:, :3, :])
        assert torch.allclose(short, all_full[:, :3, :], atol=1e-5, rtol=1e-5)

    print('PASS: 每层缓存、前缀重算/增量一致、旧位置因果不变性')
    print('注意：参数更新、旧 token 或位置变化后，不能无条件沿用缓存。')


if __name__ == '__main__':
    main()
