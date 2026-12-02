import argparse
import csv
import json
import platform
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn

from models.model_factory import create_model
from utils.dataset import load_data, project_path
from utils.augmentations import MODES
from utils.engine import run_epoch, seed_everything
from utils.records import record_experiment
from utils.training_strategies import create_scheduler
from utils.visualization import export_validation, plot_history, plot_samples, save_json


def save_checkpoint(path, payload):
    temporary = path.with_suffix('.tmp')
    torch.save(payload, temporary)
    temporary.replace(path)


def save_history(directory, history):
    with (directory / 'training_history.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)


def load_checkpoint(path):
    # 仅加载由本项目在本地创建的检查点：这些检查点包含随机数生成器状态。
    return torch.load(path, map_location='cpu', weights_only=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/baseline.yaml')
    parser.add_argument('--output', default='outputs/e0_baseline')
    parser.add_argument('--mode', choices=['train', 'evaluate'], default='train')
    parser.add_argument('--epochs', type=int, help='Total target epochs, including resumed epochs')
    parser.add_argument('--threads', type=int)
    parser.add_argument('--resume', action='store_true', help='Resume last completed epoch')
    parser.add_argument('--train-limit', type=int, default=0, help='Smoke check only; 0 = all training data')
    parser.add_argument('--val-limit', type=int, default=0, help='Smoke check only; 0 = all validation data')
    args = parser.parse_args()
    directory = project_path(args.output)
    if args.mode == 'evaluate':
        checkpoint = load_checkpoint(directory / 'best_model.pth')
        config = json.loads((directory / 'config.json').read_text(encoding='utf-8'))
    else:
        config = yaml.safe_load(project_path(args.config).read_text(encoding='utf-8'))
        config['planned_epochs'] = config['epochs']
        if args.epochs is not None:
            config['epochs'] = args.epochs
        if args.threads is not None:
            config['num_threads'] = args.threads
        config.update(train_limit=args.train_limit, val_limit=args.val_limit)
        if args.resume:
            checkpoint = load_checkpoint(directory / 'last_model.pth')
            for key, value in checkpoint['config'].items():
                if key != 'epochs' and config.get(key) != value:
                    raise ValueError(f'Resume configuration mismatch: {key}')
            if config['epochs'] < checkpoint['epoch']:
                raise ValueError('Target epochs must not precede the saved epoch')
        elif directory.exists() and any(directory.iterdir()):
            raise FileExistsError('Output directory is not empty; use --resume or a new --output')
    if (config['epochs'] < 1 or config['batch_size'] < 1 or config['num_threads'] < 1
            or config['train_limit'] < 0 or config['val_limit'] < 0
            or config['train_limit'] > 45000 or config['val_limit'] > 5000):
        raise ValueError('Invalid epoch, batch, thread or subset setting')
    if config['augmentation'] not in MODES or config['scheduler'] not in ('none', 'cosine') or config['loss'] != 'cross_entropy':
        raise ValueError('Unsupported augmentation, scheduler or loss')
    if config['experiment'] == 'E0' and config['augmentation'] != 'none':
        raise ValueError('E0 must use no augmentation')
    if config['scheduler'] == 'cosine' and config['epochs'] > config.get('cosine_t_max', 50):
        raise ValueError('Cosine target epochs exceed the configured horizon')
    if config['num_workers'] != 0:
        raise ValueError('E0 uses num_workers=0 to preserve exact epoch-boundary resume')
    seed_everything(config['seed'], config['num_threads'])
    device = torch.device(config['device'])
    train, val, generator, metadata = load_data(config, config['train_limit'], config['val_limit'])
    run_kind = ('smoke' if config['train_limit'] or config['val_limit'] else
                'screening' if config['epochs'] < config['planned_epochs'] else 'full')
    if args.resume or args.mode == 'evaluate':
        if checkpoint['metadata'] != metadata:
            raise ValueError('Data split or normalization changed since checkpoint creation')
    directory.mkdir(parents=True, exist_ok=True)
    figures = directory / 'figures'
    figures.mkdir(exist_ok=True)
    model = create_model(config).to(device, memory_format=torch.channels_last)
    criterion = nn.CrossEntropyLoss()
    parameters = sum(p.numel() for p in model.parameters())
    if args.mode == 'train':
        optimizer = torch.optim.SGD(model.parameters(), lr=config['learning_rate'],
                                    momentum=config['momentum'], weight_decay=config['weight_decay'])
        scheduler = create_scheduler(optimizer, config)
        history, best_accuracy, best_loss, best_epoch, start = [], -1.0, float('inf'), 0, 1
        if args.resume:
            model.load_state_dict(checkpoint['model'])
            optimizer.load_state_dict(checkpoint['optimizer'])
            if scheduler is not None:
                if checkpoint.get('scheduler') is None:
                    raise ValueError('Cosine checkpoint has no scheduler state')
                scheduler.load_state_dict(checkpoint['scheduler'])
            elif checkpoint.get('scheduler') is not None:
                raise ValueError('Cannot resume a scheduled checkpoint without its scheduler')
            history = checkpoint['history']
            best_accuracy, best_loss, best_epoch = checkpoint['best_accuracy'], checkpoint['best_loss'], checkpoint['best_epoch']
            start = checkpoint['epoch'] + 1
            random.setstate(checkpoint['rng_python'])
            np.random.set_state(checkpoint['rng_numpy'])
            torch.set_rng_state(checkpoint['rng_torch'])
            generator.set_state(checkpoint['rng_loader'])
        save_json(directory / 'config.json', config)
        save_json(directory / 'data_metadata.json', metadata)
        save_json(directory / 'environment.json', {
            'python': platform.python_version(), 'torch': torch.__version__,
            'platform': platform.platform(), 'processor': platform.processor(),
            'device': str(device), 'threads': torch.get_num_threads(),
            'deterministic_algorithms': True, 'memory_format': 'channels_last',
        })
        (directory / 'model.txt').write_text(str(model) + f'\nParameters: {parameters}\n', encoding='utf-8')
        print(f'{config["experiment"]} {config["augmentation"]} {run_kind}: {parameters:,} parameters; train={len(train.dataset)}, '
              f'validation={len(val.dataset)}, device={device}, threads={torch.get_num_threads()}', flush=True)
        for epoch in range(start, config['epochs'] + 1):
            print(f'Epoch {epoch}/{config["epochs"]}', flush=True)
            started = time.perf_counter()
            training = run_epoch(model, train, criterion, device, optimizer, config['log_every'])
            validation = run_epoch(model, val, criterion, device)
            row = {'epoch': epoch, 'train_loss': training['loss'], 'val_loss': validation['loss'],
                   'train_accuracy': training['accuracy'], 'val_accuracy': validation['accuracy'],
                   'learning_rate': optimizer.param_groups[0]['lr'],
                   'epoch_time': time.perf_counter() - started,
                   'train_time': training['seconds'], 'val_time': validation['seconds']}
            history.append(row)
            improved = (validation['accuracy'] > best_accuracy or
                        (validation['accuracy'] == best_accuracy and validation['loss'] < best_loss))
            if improved:
                best_accuracy, best_loss, best_epoch = validation['accuracy'], validation['loss'], epoch
            # 历史记录保存本轮实际使用的学习率；检查点保存下一轮将使用的学习率。
            if scheduler is not None:
                scheduler.step()
            payload = {
                'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'config': config,
                'scheduler': scheduler.state_dict() if scheduler is not None else None,
                'metadata': metadata, 'epoch': epoch, 'history': history,
                'best_accuracy': best_accuracy, 'best_loss': best_loss, 'best_epoch': best_epoch,
                'rng_python': random.getstate(), 'rng_numpy': np.random.get_state(),
                'rng_torch': torch.get_rng_state(), 'rng_loader': generator.get_state(),
            }
            save_checkpoint(directory / 'last_model.pth', payload)
            if improved:
                save_checkpoint(directory / 'best_model.pth', payload)
            save_history(directory, history)
            plot_history(history, figures)
            save_json(directory / 'status.json', {
                'run_kind': run_kind, 'completed_epochs': epoch, 'target_epochs': config['epochs'],
                'best_epoch': best_epoch, 'best_val_accuracy': best_accuracy,
                'test_evaluated': False, 'state': 'training',
            })
            print(f'  train_loss={training["loss"]:.4f} val_loss={validation["loss"]:.4f} '
                  f'train_acc={training["accuracy"]:.4%} val_acc={validation["accuracy"]:.4%} '
                  f'time={row["epoch_time"]:.1f}s best_epoch={best_epoch}', flush=True)
        checkpoint = load_checkpoint(directory / 'best_model.pth')
        # 保存本次完成的运行轮数，即使最佳检查点来自更早的轮次。
        save_json(directory / 'best_config.json', dict(config, best_epoch=checkpoint['epoch'],
                  best_val_accuracy=checkpoint['best_accuracy'], parameters=parameters,
                  run_kind=run_kind, selection='max validation accuracy; tie: min validation loss'))
        plot_samples(train, metadata['classes'], figures)
    else:
        history = load_checkpoint(directory / 'last_model.pth')['history']
        plot_history(history, figures)
    model.load_state_dict(checkpoint['model'])
    validation = run_epoch(model, val, criterion, device)
    summary = export_validation(validation, val, metadata, directory / 'validation', checkpoint['epoch'], run_kind)
    summary.update(parameters=parameters, completed_epochs=len(history),
                   total_epoch_seconds=sum(row['epoch_time'] for row in history))
    save_json(directory / 'summary.json', summary)
    record_experiment(directory, config, summary)
    if args.mode == 'train':
        save_json(directory / 'status.json', {
            'run_kind': run_kind, 'completed_epochs': len(history), 'target_epochs': config['epochs'],
            'best_epoch': checkpoint['epoch'], 'best_val_accuracy': validation['accuracy'],
            'test_evaluated': False, 'state': 'completed',
        })
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
