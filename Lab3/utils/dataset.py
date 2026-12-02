"""E0 数据加载器仅公开官方训练划分，不会读取测试数据。"""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from .augmentations import build_transform

ROOT = Path(__file__).resolve().parents[1]


def project_path(value):
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def load_data(config, train_limit=0, val_limit=0):
    info = json.loads(project_path(config['dataset_info']).read_text(encoding='utf-8'))
    split_path = project_path(config['split_file'])
    with np.load(split_path) as split:
        train_indices, val_indices = split['train'].copy(), split['val'].copy()
    combined = np.concatenate([train_indices, val_indices])
    if (len(train_indices) != 45000 or len(val_indices) != 5000
            or not np.array_equal(np.sort(combined), np.arange(50000))):
        raise ValueError('Expected a disjoint complete 45000/5000 training partition')
    if train_limit:
        train_indices = train_indices[:train_limit]
    if val_limit:
        val_indices = val_indices[:val_limit]
    train_transform = build_transform(info['mean'], info['std'], config['augmentation'], training=True)
    val_transform = build_transform(info['mean'], info['std'], config['augmentation'], training=False)
    # 使用独立实例，避免未来的训练增强影响验证集。
    train_base = datasets.CIFAR10(project_path(config['data_dir']), train=True,
                                 download=False, transform=train_transform)
    val_base = datasets.CIFAR10(project_path(config['data_dir']), train=True,
                               download=False, transform=val_transform)
    generator = torch.Generator().manual_seed(config['seed'])
    options = dict(batch_size=config['batch_size'], num_workers=config['num_workers'])
    train = DataLoader(Subset(train_base, train_indices), shuffle=True,
                       generator=generator, **options)
    val = DataLoader(Subset(val_base, val_indices), shuffle=False, **options)
    metadata = dict(info, train_size=len(train_indices), val_size=len(val_indices),
                    split_sha256=hashlib.sha256(split_path.read_bytes()).hexdigest(),
                    evaluation_split='validation', test_evaluated=False)
    return train, val, generator, metadata
