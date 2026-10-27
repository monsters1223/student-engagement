"""在 PyCharm 中运行此文件，确认解释器和 PyTorch 可以使用。

这里只用两个虚构样本检查计算流程，不是学生参与度实验，
不读取真实数据，也不产生可以写进论文的实验结果。
"""

import sys

import numpy as np
import pandas as pd
import sklearn
import torch
from torch import nn


def main():
    print("Python 解释器：", sys.executable)
    print("PyTorch 版本：", torch.__version__)
    print("NumPy 版本：", np.__version__)
    print("pandas 版本：", pd.__version__)
    print("scikit-learn 版本：", sklearn.__version__)
    print("CUDA 是否可用：", torch.cuda.is_available())

    # 两个虚构样本，每个样本有三个数字特征。
    # 真实实验中，features 将来自数据文件，labels 将来自人工标注。
    features = torch.tensor([[0.2, 0.5, 0.1], [0.8, 0.3, 0.6]])
    labels = torch.tensor([0, 2], dtype=torch.long)

    torch.manual_seed(42)
    model = nn.Linear(3, 4)  # 三个输入特征，四个输出类别。
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

    optimizer.zero_grad()
    scores = model(features)  # 前向计算。
    loss = nn.CrossEntropyLoss()(scores, labels)  # 与标签比较。
    loss.backward()  # 计算梯度。
    optimizer.step()  # 更新参数一次。

    print("输入形状：", tuple(features.shape), "= 样本数 × 特征数")
    print("输出形状：", tuple(scores.shape), "= 样本数 × 类别数")
    print("检查通过：前向计算、反向传播和一次参数更新均正常。")
    print("注意：这是虚构数据的环境检查，没有评估真实预测能力。")


if __name__ == "__main__":
    main()
