"""离线实验 04：Python 协议、关键字展开、Dataset 与 Batch 合同。

运行：python notes/examples/04_python_and_batch.py
使用人工张量代替 tokenizer 输出，不依赖 Transformers，不下载资源。
"""

import torch
from torch.utils.data import Dataset, DataLoader


class ToyDataset(Dataset):
    def __init__(self):
        self.rows = [([1, 2, 0], 1), ([3, 0, 0], 0), ([2, 3, 1], 1)]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        ids, label = self.rows[index]
        # 模拟 tokenizer 单句返回 [1,T]，再按本项目合同移除 singleton。
        input_ids = torch.tensor([ids], dtype=torch.long).squeeze(0)
        return {
            'input_ids': input_ids,
            'attention_mask': (input_ids != 0).long(),
            'labels': torch.tensor(label, dtype=torch.long),
        }


class Scaler:
    def __init__(self, scale):
        self.scale = scale

    def __call__(self, x):
        return x * self.scale


def add(a, b):
    return a + b


def main() -> None:
    assert add(*[2, 3]) == 5
    assert add(**{'a': 2, 'b': 3}) == 5
    assert Scaler(3)(4) == 12

    dataset = ToyDataset()
    assert len(dataset) == 3
    sample = dataset[0]
    assert sample['input_ids'].shape == (3,)
    assert sample['labels'].shape == ()
    loader = DataLoader(dataset, batch_size=2, shuffle=False, num_workers=0)
    iterator = iter(loader)
    batch1 = next(iterator)
    batch2 = next(iterator)
    assert batch1['input_ids'].shape == (2, 3)
    assert batch1['labels'].shape == (2,)
    assert batch2['input_ids'].shape == (1, 3)  # 最后一批不足两个样本。
    print('fields:', list(batch1.keys()))
    for key, value in batch1.items():
        print(key, value.shape, value.dtype)

    # 新字典只保留输入，原来的 batch 仍包含 labels。
    features = {key: value for key, value in batch1.items() if key != 'labels'}
    assert 'labels' not in features and 'labels' in batch1
    # squeeze 不会将真正的 B=2 轴挤掉。
    assert batch1['input_ids'].squeeze(0).shape == (2, 3)
    # 整数索引移除轴，切片保留轴。
    x = torch.zeros(2, 3, 4)
    assert x[:, 0, :].shape == (2, 4)
    assert x[:, 0:1, :].shape == (2, 1, 4)
    print('PASS: 可调用对象、参数展开、Dataset、Batch、索引与切片')


if __name__ == '__main__':
    main()
