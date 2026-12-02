"""三阶段 CIFAR-10 基线模型：每阶段使用两层卷积后进行池化。"""
from torch import nn


class BaselineCNN(nn.Module):
    def __init__(self, channels=(64, 128, 256), dropout=0.0, num_classes=10):
        super().__init__()
        if len(channels) != 3 or any(c <= 0 for c in channels):
            raise ValueError('Exactly three positive channel widths are required')
        stages = []
        in_channels = 3
        for out_channels in channels:
            stages.append(nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
                nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            ))
            in_channels = out_channels
        self.stages = nn.Sequential(*stages)
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout),
            nn.Linear(channels[-1], num_classes),
        )

    def forward(self, images):
        # 原始 logits：CrossEntropyLoss 内部会应用对数 Softmax。
        return self.classifier(self.stages(images))
