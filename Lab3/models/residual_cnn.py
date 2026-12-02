"""卷积结构与基线匹配，使用投影捷径，并可选添加 SE 模块。"""
import torch
from torch import nn

from .cnn import BaselineCNN
from .se_block import SEBlock


class ResidualBlock(nn.Module):
    def __init__(self, plain_stage, in_channels, out_channels, stage, seed,
                 use_se=False, reduction=16):
        super().__init__()
        # 复用普通 CNN 中相同初始化方式的主分支层。
        self.conv1, self.bn1 = plain_stage[0], plain_stage[1]
        self.conv2, self.bn2 = plain_stage[3], plain_stage[4]
        self.relu = nn.ReLU(inplace=True)
        self.pool = plain_stage[6]
        # 隔离额外参数的初始化，避免影响共享主干和数据随机数状态。
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + 10000 + stage)
            self.shortcut = nn.Sequential(nn.Conv2d(in_channels, out_channels, 1, bias=False),
                                          nn.BatchNorm2d(out_channels))
        self.se = nn.Identity()
        if use_se:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed + 20000 + stage)
                self.se = SEBlock(out_channels, reduction)

    def forward(self, images):
        shortcut = self.shortcut(images)
        features = self.relu(self.bn1(self.conv1(images)))
        features = self.bn2(self.conv2(features))
        features = self.se(features)
        return self.pool(self.relu(features + shortcut))


class ResidualCNN(BaselineCNN):
    def __init__(self, channels=(64, 128, 256), dropout=0.0, num_classes=10,
                 se_stages=(), se_reduction=16, seed=2026):
        if len(set(se_stages)) != len(se_stages) or any(stage not in (1, 2, 3) for stage in se_stages):
            raise ValueError('SE stages must be unique values from 1, 2, 3')
        super().__init__(channels, dropout, num_classes)
        widths = (3, *channels)
        self.stages = nn.Sequential(*[
            ResidualBlock(plain, widths[i], widths[i+1], i+1, seed,
                          use_se=i+1 in se_stages, reduction=se_reduction)
            for i, plain in enumerate(self.stages)
        ])
