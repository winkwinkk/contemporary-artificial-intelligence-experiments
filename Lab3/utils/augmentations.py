"""明确定义 E1 数据变换；所有随机性均使用已保存状态的 Torch 随机数生成器。"""
import torch
from torchvision import transforms

MODES = ('none', 'crop', 'flip', 'crop_flip', 'crop_flip_cutout')


class Cutout:
    """对每张图像生成一处方形遮罩，中心位置均匀随机，超出边界时自动裁剪。

    在归一化之后应用，因此零值遮罩对应训练集的 RGB 均值。
    """
    def __init__(self, length=16):
        if length < 1:
            raise ValueError('Cutout length must be positive')
        self.length = length

    def __call__(self, image):
        _, height, width = image.shape
        y = int(torch.randint(height, (1,)))
        x = int(torch.randint(width, (1,)))
        low = self.length // 2
        high = self.length - low
        output = image.clone()
        output[:, max(0, y-low):min(height, y+high), max(0, x-low):min(width, x+high)] = 0
        return output


def build_transform(mean, std, mode='none', training=False):
    if mode not in MODES:
        raise ValueError(f'Unknown augmentation: {mode}')
    steps = []
    if training and 'crop' in mode:
        steps.append(transforms.RandomCrop(32, padding=4))
    if training and 'flip' in mode:
        steps.append(transforms.RandomHorizontalFlip(p=0.5))
    steps.extend([transforms.ToTensor(), transforms.Normalize(mean, std)])
    if training and mode == 'crop_flip_cutout':
        steps.append(Cutout(16))
    return transforms.Compose(steps)
