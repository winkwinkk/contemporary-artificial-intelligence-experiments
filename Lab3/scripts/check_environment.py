"""离线冒烟检查：真实数据 → CNN → 损失 → 反向传播 → 优化器。"""
import json
import platform
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

ROOT = Path(__file__).resolve().parents[1]


def main():
    torch.manual_seed(2026)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    info = json.loads((ROOT / 'data/dataset_info.json').read_text(encoding='utf-8'))
    split = np.load(ROOT / 'data/splits/cifar10_seed2026.npz')
    assert len(split['train']) == 45000 and len(split['val']) == 5000
    assert not np.intersect1d(split['train'], split['val']).size
    transform = transforms.Compose([
        transforms.ToTensor(), transforms.Normalize(info['mean'], info['std'])
    ])
    dataset = datasets.CIFAR10(ROOT / 'data', train=True, transform=transform)
    loader = DataLoader(Subset(dataset, split['train'][:32]), batch_size=32, num_workers=0)
    images, labels = next(iter(loader))
    model = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.ReLU(),
                          nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(8, 10))
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    before = model[0].weight.detach().clone()
    loss = nn.CrossEntropyLoss()(model(images), labels)
    assert torch.isfinite(loss)
    loss.backward()
    optimizer.step()
    assert not torch.equal(before, model[0].weight)
    report = {
        'python': sys.version, 'executable': sys.executable, 'platform': platform.platform(),
        'packages': {name: version(name) for name in [
            'torch', 'torchvision', 'numpy', 'matplotlib', 'scikit-learn', 'pandas',
            'seaborn', 'tqdm', 'PyYAML', 'tensorboard', 'ipykernel']},
        'cuda_available': torch.cuda.is_available(), 'torch_cuda': torch.version.cuda,
        'batch_shape': list(images.shape), 'smoke_loss': loss.item(),
        'forward_backward_optimizer': 'passed',
        'note': 'This is an environment check, not an experiment training result.',
    }
    output = ROOT / 'outputs'
    output.mkdir(exist_ok=True)
    (output / 'environment_check.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
