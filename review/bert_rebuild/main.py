"""BERT 重建 · 最后一关：把所有模块串成完整项目。

目标：
原始文本
    -> Dataset
    -> DataLoader
    -> BERT Classifier
    -> Training Loop
    -> Evaluation

这一关没有新的深度学习知识，重点只练：
“一个工程的总入口应该怎样组织各个模块”。
"""

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from transformers.pipelines.text_classification import ClassificationFunction

from dataset import TextClassificationDataset
from evaluate import evaluate
from model import BertClassifier
from train_loop import train


MODEL_NAME = "google-bert/bert-base-chinese"
MAX_LENGTH = 32
BATCH_SIZE = 2
EPOCHS = 2
NUM_LABELS = 2


TRAIN_EXAMPLES = [
    {"text": "这家店的服务非常好以后还会再来", "label": 1},
    {"text": "电影节奏紧凑演员表现也很自然", "label": 1},
    {"text": "这本书讲得很清楚对初学者很友好", "label": 1},
    {"text": "产品做工不错使用起来也很方便", "label": 1},
    {"text": "服务态度很差等了很久也没人处理", "label": 0},
    {"text": "电影剧情混乱看完完全不知道在讲什么", "label": 0},
    {"text": "这本书内容重复而且错误很多", "label": 0},
    {"text": "产品质量很差用了两天就坏了", "label": 0},
]


VALID_EXAMPLES = [
    {"text": "这次体验让我很满意", "label": 1},
    {"text": "酒店房间很干净工作人员也很热情", "label": 1},
    {"text": "这次体验非常糟糕不会再来了", "label": 0},
    {"text": "酒店卫生很差晚上还特别吵", "label": 0},
]


def main():
    # TODO 1：
    # 加载 tokenizer。
    #
    # tokenizer = ...
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME
    )
    # TODO 2：
    # 分别创建 train_dataset / valid_dataset。
    #
    # 输入：
    # TRAIN_EXAMPLES / VALID_EXAMPLES
    # tokenizer
    # MAX_LENGTH
    
    train_dataset = TextClassificationDataset(
        TRAIN_EXAMPLES,
        tokenizer,
        MAX_LENGTH
    )

    valid_dataset = TextClassificationDataset(
        VALID_EXAMPLES,
        tokenizer,
        MAX_LENGTH
    )

    # TODO 3：
    # 分别创建 train_dataloader / valid_dataloader。
    #
    # train:
    #   batch_size = BATCH_SIZE
    #   shuffle = True
    #
    # valid:
    #   batch_size = BATCH_SIZE
    #   shuffle = False

    train_dataloader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    valid_dataloader = DataLoader(
        valid_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    # TODO 4：
    # 创建 BertClassifier。
    #
    # 参数：
    # MODEL_NAME
    # num_labels = NUM_LABELS
    # dropout = 0.1
    # pooling = "mean"
    #
    # 这里使用 mean 是为了把你刚复习的 Masked Mean Pooling
    # 真正接进最终项目。
    model = BertClassifier(
        model_name=MODEL_NAME,
        num_labels=NUM_LABELS,
        dropout=0.1,
        pooling="mean"
    )


    # TODO 5：
    # 创建 device：
    # cuda 可用就使用 cuda，否则 cpu。
    #
    # 然后把 model 搬到 device。
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model.to(device)
    # TODO 6：
    # 创建：
    # criterion = CrossEntropyLoss
    # optimizer = AdamW(model.parameters(), lr=2e-5)
    criterion = torch.nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=2e-5
    )
    # TODO 7：
    # 调用 train(...)
    #
    # 得到：
    # history: list[float]
    #
    # 需要传入：
    # model
    # train_dataloader
    # optimizer
    # criterion
    # device
    # epochs=EPOCHS

    history = train(
        model,
        train_dataloader,
        optimizer,
        criterion,
        device,
        EPOCHS
    )

    # TODO 8：
    # 调用 evaluate(...)
    #
    # 得到：
    # metrics: dict
    #
    # 需要传入：
    # model
    # valid_dataloader
    # device

    result = evaluate(
        model,
        valid_dataloader,
        device
    )

    # TODO 9：
    # 打印 history。
    #
    # 然后打印：
    # accuracy
    # precision
    # recall
    # f1
    print("history:",history)

    print("accuracy:",result["accuracy"])
    print("precision:",result["precision"])    
    print("recall:",result["recall"])
    print("f1:",result["f1"])        

if __name__ == "__main__":
    main()
