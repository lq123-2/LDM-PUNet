import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLossRegression(nn.Module):
    """
    回归任务的Focal Loss实现

    参数:
        alpha: 平衡因子 (默认为2.0)
        gamma: 调节难易样本权重的参数 (默认为1.0)
        reduction: 'mean'或'sum' (默认为'mean')
    """

    def __init__(self, alpha=2.0, gamma=1.0, reduction='mean'):
        super(FocalLossRegression, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, y_pred, y_true):
        # 计算绝对误差
        loss = torch.abs(y_pred - y_true)

        # 计算Focal Loss权重
        focal_weight = torch.pow(loss, self.gamma)

        # 应用alpha参数
        if self.alpha > 0:
            focal_weight = self.alpha * focal_weight

        # 计算加权损失
        focal_loss = focal_weight * loss

        # 根据reduction参数返回结果
        if self.reduction == 'mean':
            return torch.mean(focal_loss)
        elif self.reduction == 'sum':
            return torch.sum(focal_loss)
        else:
            return focal_loss



# 创建模型预测和真实值
y_pred = torch.tensor([1.5, 2.0, 3.2, 4.8], requires_grad=True)
y_true = torch.tensor([1.0, 2.5, 3.0, 5.0])

# 初始化Focal Loss
criterion = FocalLossRegression(alpha=2.0, gamma=1.0)

# 计算损失
loss = criterion(y_pred, y_true)
print("Focal Loss:", loss.item())

# 反向传播示例
loss.backward()