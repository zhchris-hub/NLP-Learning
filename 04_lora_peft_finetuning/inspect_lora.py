"""Project 03: inspect trainable parameters before/after LoRA."""


def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def print_parameter_report(model):
    total, trainable = count_parameters(model)
    ratio = 100.0 * trainable / total if total else 0.0
    print(f"total params:     {total:,}")
    print(f"trainable params: {trainable:,}")
    print(f"trainable ratio:  {ratio:.4f}%")
