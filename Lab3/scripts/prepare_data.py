"""下载并校验 CIFAR-10，保存可复现的分层数据划分。"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split
from torchvision.datasets import CIFAR10

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--download', action='store_true')
    args = parser.parse_args()
    data = ROOT / 'data'
    train = CIFAR10(data, train=True, download=args.download)
    test = CIFAR10(data, train=False, download=args.download)
    targets = np.asarray(train.targets)
    train_idx, val_idx = train_test_split(
        np.arange(len(train)), test_size=5000, random_state=2026,
        stratify=targets,
    )
    assert len(train) == 50000 and len(test) == 10000
    assert train.data.shape == (50000, 32, 32, 3)
    assert not np.intersect1d(train_idx, val_idx).size
    assert len(np.unique(np.concatenate([train_idx, val_idx]))) == 50000
    splits = data / 'splits'
    splits.mkdir(parents=True, exist_ok=True)
    np.savez(splits / 'cifar10_seed2026.npz', train=train_idx, val=val_idx)
    # 只使用训练子集计算归一化参数，并分批限制内存占用。
    channel_sum = np.zeros(3, dtype=np.float64)
    channel_sq_sum = np.zeros(3, dtype=np.float64)
    count = 0
    for start in range(0, len(train_idx), 500):
        pixels = train.data[train_idx[start:start + 500]].astype(np.float64) / 255
        channel_sum += pixels.sum(axis=(0, 1, 2))
        channel_sq_sum += (pixels ** 2).sum(axis=(0, 1, 2))
        count += pixels.shape[0] * 32 * 32
    mean = channel_sum / count
    std = np.sqrt(channel_sq_sum / count - mean ** 2)
    report = {
        'seed': 2026, 'classes': train.classes,
        'train_size': len(train_idx), 'val_size': len(val_idx), 'test_size': len(test),
        'train_per_class': np.bincount(targets[train_idx]).tolist(),
        'val_per_class': np.bincount(targets[val_idx]).tolist(),
        'test_per_class': np.bincount(test.targets).tolist(),
        'mean': mean.tolist(), 'std': std.tolist(),
        'normalization_source': '45000-image training subset only',
        'source': 'https://www.cs.toronto.edu/~kriz/cifar.html',
        'integrity': 'torchvision checked the MD5 hashes of all CIFAR-10 batches',
    }
    (data / 'dataset_info.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
