# 离线复习实验

[返回笔记目录](../README.md)

五个小实验用来把公式与语法变成可观察数值。需要 Python 与 PyTorch；不需要 Transformers、不下载模型、不访问网络、不写训练检查点。它们不是预训练语言模型，不代表真实任务性能。

在仓库根目录、已有可用 PyTorch 环境中运行：

```powershell
python notes/examples/run_all.py
```

或者单独运行：

```powershell
python notes/examples/01_parameters_and_embedding.py
python notes/examples/02_attention_and_masks.py
python notes/examples/03_causal_cache.py
python notes/examples/04_python_and_batch.py
python notes/examples/05_decoding_and_loss.py
```

| 文件 | 看什么 | 对应章节 |
|---|---|---|
| 01 | forward/backward/step、查表、one-hot、Linear方向 | 01、03 |
| 02 | 分数矩阵、Softmax、加权和、mask、多头轴 | 09、10、18 |
| 03 | 两层微型因果模型的缓存/重算一致性 | 12、13 |
| 04 | 对象调用、kwargs、Dataset与DataLoader的合同 | 19、20、22 |
| 05 | 温度、top-k、top-p边界、采样与CE | 01、17 |

每个实验含 assert：断言失败会抛异常，不会假装成功。浮点比较采用容差；不要把末尾小数差异当成理论矛盾。缓存实验仅证明这份确定性微型实现中的计算关系，不是性能 benchmark，也不证明所有模型配置都可无条件共享缓存。

建议先读脚本顶部的职责与 main，再读辅助类/函数；先预测打印 shape，然后运行核对。实际执行环境与验证结果见[验证记录](../VALIDATION.md)。
