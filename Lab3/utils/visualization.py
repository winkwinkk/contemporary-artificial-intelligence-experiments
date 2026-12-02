"""仅为 E0 生成验证集图表和可读的机器指标。"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
from sklearn.metrics import confusion_matrix, f1_score


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')


def plot_history(history, directory):
    for metric, label in [('loss', '交叉熵损失'), ('accuracy', '准确率')]:
        fig, ax = plt.subplots(figsize=(7, 4))
        epochs = [row['epoch'] for row in history]
        for split in ('train', 'val'):
            ax.plot(epochs, [row[f'{split}_{metric}'] for row in history],
                    marker='o', markersize=3, label=split)
        ax.set(xlabel='轮次', ylabel=label, title=f'训练和验证：{label}')
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.legend()
        ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(directory / f'{metric}_curve.png', dpi=160)
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot([row['epoch'] for row in history], [row['learning_rate'] for row in history])
    ax.set(xlabel='轮次', ylabel='使用的学习率', title='实际每轮学习率')
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(directory / 'learning_rate_curve.png', dpi=160)
    plt.close(fig)


def export_validation(result, loader, metadata, directory, epoch, run_kind):
    directory.mkdir(parents=True, exist_ok=True)
    classes = metadata['classes']
    targets = np.asarray(result['targets'])
    predictions = np.asarray(result['predictions'])
    cm = confusion_matrix(targets, predictions, labels=np.arange(10))
    totals = cm.sum(axis=1)
    per_class = np.divide(cm.diagonal(), totals, out=np.zeros(10, dtype=float), where=totals > 0)
    summary = {
        'evaluation_split': 'validation', 'test_evaluated': False, 'run_kind': run_kind,
        'checkpoint_epoch': epoch, 'samples': len(targets), 'accuracy': result['accuracy'],
        'loss': result['loss'], 'macro_f1': f1_score(targets, predictions, labels=list(range(10)),
                                                  average='macro', zero_division=0),
        'per_class': [{'class': name, 'correct': int(cm[i, i]), 'total': int(totals[i]),
                       'accuracy': float(per_class[i])} for i, name in enumerate(classes)],
    }
    save_json(directory / 'validation_metrics.json', summary)
    with (directory / 'per_class_accuracy.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['class', 'correct', 'total', 'accuracy'])
        writer.writeheader()
        writer.writerows(summary['per_class'])
    np.savetxt(directory / 'confusion_matrix.csv', cm, delimiter=',', fmt='%d',
               header=','.join(classes), comments='')
    with (directory / 'validation_predictions.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['original_train_index', 'true_class', 'predicted_class', 'confidence'])
        writer.writerows(zip(loader.dataset.indices.tolist(), targets.tolist(),
                            predictions.tolist(), result['confidences']))
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(cm, cmap='Blues')
    ax.set(xticks=range(10), yticks=range(10), xticklabels=classes, yticklabels=classes,
           xlabel='预测类别', ylabel='真实类别', title='验证集混淆矩阵')
    plt.setp(ax.get_xticklabels(), rotation=45, ha='right')
    for i in range(10):
        for j in range(10):
            ax.text(j, i, str(cm[i, j]), ha='center', va='center',
                    color='white' if cm[i, j] > cm.max() / 2 else 'black', fontsize=8)
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(directory / 'confusion_matrix.png', dpi=160)
    plt.close(fig)
    wrong = np.flatnonzero(targets != predictions)[:10]
    if len(wrong):
        fig, axes = plt.subplots(2, 5, figsize=(13, 7))
        for ax in axes.flat:
            ax.axis('off')
        for ax, index in zip(axes.flat, wrong):
            original = loader.dataset.indices[index]
            ax.imshow(loader.dataset.dataset.data[original])
            ax.set_title(f'真实: {classes[targets[index]]}\n预测: {classes[predictions[index]]}\n'
                         f'p={result["confidences"][index]:.2f}', fontsize=9)
        fig.suptitle('验证错误：前 10 个（按固定拆分顺序）')
        fig.tight_layout(rect=(0, 0, 1, 0.94), h_pad=2.4)
        fig.savefig(directory / 'misclassified_samples.png', dpi=160)
        plt.close(fig)
    return summary


def plot_samples(loader, classes, directory):
    base, indices = loader.dataset.dataset, loader.dataset.indices
    labels = np.asarray(base.targets)
    fig, axes = plt.subplots(10, 5, figsize=(8, 13))
    for label, name in enumerate(classes):
        chosen = indices[labels[indices] == label][:5]
        for col, ax in enumerate(axes[label]):
            ax.axis('off')
            if col < len(chosen):
                ax.imshow(base.data[chosen[col]])
            if col == 0:
                ax.set_title(name, fontsize=9, loc='left')
    fig.suptitle('CIFAR-10 训练样本')
    fig.tight_layout()
    fig.savefig(directory / 'dataset_samples.png', dpi=140)
    plt.close(fig)


def plot_augmentation_examples(base, indices, mean, std, directory):
    """在独立进程中演示数据变换，不接触训练随机数生成器。"""
    import torch
    from PIL import Image
    from .augmentations import build_transform, MODES
    chosen = indices[:5]
    fig, axes = plt.subplots(6, 5, figsize=(10, 12))
    mean_tensor = torch.tensor(mean)[:, None, None]
    std_tensor = torch.tensor(std)[:, None, None]
    for col, index in enumerate(chosen):
        original = base.data[index]
        axes[0, col].imshow(original)
        axes[0, col].set_title(base.classes[base.targets[index]])
        for row, mode in enumerate(MODES, 1):
            torch.manual_seed(2026 + col)
            output = build_transform(mean, std, mode, training=True)(Image.fromarray(original))
            display = (output*std_tensor + mean_tensor).clamp(0, 1).permute(1, 2, 0).numpy()
            axes[row, col].imshow(display)
    for row, name in enumerate(['原图', 'A0 归一化', 'A1 裁剪', 'A2 翻转', 'A3 裁剪+翻转', 'A4 +Cutout']):
        for ax in axes[row]:
            ax.set_xticks([])
            ax.set_yticks([])
        axes[row, 0].set_ylabel(name, fontsize=10)
    fig.suptitle('E1 训练增强示例（固定插图种子）')
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(directory / 'augmentation_examples.png', dpi=160)
    plt.close(fig)
