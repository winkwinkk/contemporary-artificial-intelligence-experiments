"""审计 E1 实验并导出轮次预算相同的数据增强对照结果。"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / 'outputs/e1'
NAMES = ['A0 Normalize', 'A1 Crop', 'A2 Flip', 'A3 Crop+Flip', 'A4 Crop+Flip+Cutout']


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def load_run(path, epochs):
    summary = read_json(path / 'summary.json')
    config = read_json(path / 'config.json')
    status = read_json(path / 'status.json')
    metadata = read_json(path / 'data_metadata.json')
    with (path / 'training_history.csv').open(encoding='utf-8', newline='') as f:
        history = list(csv.DictReader(f))
    with (path / 'validation/validation_predictions.csv').open(encoding='utf-8', newline='') as f:
        predictions = list(csv.DictReader(f))
    assert status['state'] == 'completed' and len(history) == epochs == summary['completed_epochs']
    assert len(predictions) == 5000 and not summary['test_evaluated']
    with np.load(ROOT / config['split_file']) as split:
        assert np.array_equal([int(row['original_train_index']) for row in predictions], split['val'])
    cm = np.zeros((10, 10), dtype=int)
    for row in predictions:
        cm[int(row['true_class']), int(row['predicted_class'])] += 1
    assert np.all(cm.sum(axis=1) == 500)
    assert cm.trace()/5000 == summary['accuracy']
    saved_cm = np.loadtxt(path / 'validation/confusion_matrix.csv', delimiter=',', skiprows=1)
    assert np.array_equal(cm, saved_cm)
    precision = np.divide(cm.diagonal(), cm.sum(axis=0), out=np.zeros(10), where=cm.sum(axis=0)>0)
    recall = cm.diagonal()/500
    f1 = np.divide(2*precision*recall, precision+recall, out=np.zeros(10), where=precision+recall>0)
    assert np.isclose(f1.mean(), summary['macro_f1'])
    best = max(history, key=lambda row: (float(row['val_accuracy']), -float(row['val_loss'])))
    assert int(best['epoch']) == summary['checkpoint_epoch']
    assert float(best['val_accuracy']) == summary['accuracy']
    return summary, config, metadata, history


def export_comparison(paths, labels, epochs, name):
    records = [load_run(path, epochs) for path in paths]
    base_summary, base_config, base_metadata, _ = records[0]
    controls = ['seed', 'channels', 'dropout', 'batch_size', 'learning_rate', 'momentum',
                'weight_decay', 'num_workers', 'num_threads', 'device', 'scheduler', 'loss',
                'train_limit', 'val_limit', 'planned_epochs']
    for _, config, metadata, _ in records:
        assert all(config[key] == base_config[key] for key in controls)
        assert metadata == base_metadata
    rows = []
    for label, path, (summary, config, _, history) in zip(labels, paths, records):
        rows.append(dict(scheme=label, path=str(path), epochs=epochs, seed=config['seed'],
                         augmentation=config['augmentation'], best_epoch=summary['checkpoint_epoch'],
                         val_accuracy=summary['accuracy'], val_macro_f1=summary['macro_f1'],
                         val_loss=summary['loss'], last_train_accuracy=float(history[-1]['train_accuracy']),
                         last_val_accuracy=float(history[-1]['val_accuracy']),
                         delta_vs_A0_pp=(summary['accuracy']-base_summary['accuracy'])*100,
                         total_epoch_seconds=summary['total_epoch_seconds']))
    destination = DIRECTORY / name
    destination.mkdir(parents=True, exist_ok=True)
    with (destination / 'comparison.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    fig, ax = plt.subplots(figsize=(10, 5))
    values = [row['val_accuracy']*100 for row in rows]
    ax.bar(labels, values)
    for i, value in enumerate(values):
        ax.text(i, value+0.4, f'{value:.2f}%', ha='center')
    ax.set(ylabel='Best validation accuracy (%)', ylim=(0, 100),
           title=f'E1: equal {epochs}-epoch budgets, seed 2026')
    plt.setp(ax.get_xticklabels(), rotation=15, ha='right')
    fig.tight_layout()
    fig.savefig(destination / 'accuracy_comparison.png', dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for label, (_, _, _, history) in zip(labels, records):
        for ax, metric in zip(axes, ['accuracy', 'loss']):
            ax.plot([int(row['epoch']) for row in history],
                    [float(row[f'val_{metric}']) for row in history], label=label)
            ax.set(xlabel='Epoch', ylabel=f'Validation {metric}')
            ax.grid(alpha=0.2)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(destination / 'validation_curves.png', dpi=160)
    plt.close(fig)
    class_rows = []
    for label, (summary, _, _, _) in zip(labels, records):
        for baseline, current in zip(base_summary['per_class'], summary['per_class']):
            class_rows.append(dict(scheme=label, category=current['class'],
                                   accuracy=current['accuracy'],
                                   delta_vs_A0_pp=100*(current['accuracy']-baseline['accuracy'])))
    with (destination / 'per_class_comparison.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(class_rows[0]))
        writer.writeheader()
        writer.writerows(class_rows)
    classes = [row['class'] for row in base_summary['per_class']]
    delta = np.array([row['delta_vs_A0_pp'] for row in class_rows]).reshape(len(labels), 10)
    bound = max(1, abs(delta).max())
    fig, ax = plt.subplots(figsize=(12, max(3, len(labels)*0.8)))
    im = ax.imshow(delta, cmap='RdBu', vmin=-bound, vmax=bound, aspect='auto')
    ax.set(xticks=range(10), xticklabels=classes, yticks=range(len(labels)), yticklabels=labels,
           title=f'Per-class validation accuracy change vs A0 ({epochs} epochs)')
    plt.setp(ax.get_xticklabels(), rotation=40, ha='right')
    for i in range(len(labels)):
        for j in range(10):
            ax.text(j, i, f'{delta[i,j]:+.1f}', ha='center', va='center', fontsize=8,
                    color='white' if abs(delta[i,j]) > bound*0.6 else 'black')
    fig.colorbar(im, ax=ax, label='Percentage points')
    fig.tight_layout()
    fig.savefig(destination / 'per_class_changes.png', dpi=160)
    plt.close(fig)
    lines = [f'E1 {name}: equal {epochs}-epoch budgets, one fixed seed 2026.',
             'All metrics are validation metrics. Test set not evaluated.',
             'All controlled configuration fields and split metadata match. Artifact audit passed.', '']
    lines += [f'{row["scheme"]}: best val={row["val_accuracy"]:.2%}, '
              f'delta={row["delta_vs_A0_pp"]:+.2f} percentage points, '
              f'best epoch={row["best_epoch"]}, time={row["total_epoch_seconds"]:.1f}s' for row in rows]
    if name == 'screening':
        by_id = {i: row for i, row in enumerate(rows)}
        lines += ['', 'Screening ablations (percentage points):',
                  f'Crop vs none: {by_id[1]["delta_vs_A0_pp"]:+.2f}',
                  f'Flip vs none: {by_id[2]["delta_vs_A0_pp"]:+.2f}',
                  f'Crop+Flip vs Crop: {(by_id[3]["val_accuracy"]-by_id[1]["val_accuracy"])*100:+.2f}',
                  f'Crop+Flip vs Flip: {(by_id[3]["val_accuracy"]-by_id[2]["val_accuracy"])*100:+.2f}',
                  f'Adding Cutout to Crop+Flip: {(by_id[4]["val_accuracy"]-by_id[3]["val_accuracy"])*100:+.2f}',
                  'These short-budget rankings can differ after full training.']
    lines += ['', 'Largest class-level increases/decreases vs A0 (percentage points):']
    for i in range(1, len(labels)):
        ordered = np.argsort(delta[i])
        lines.append(f'{labels[i]}: largest increase {classes[ordered[-1]]} {delta[i,ordered[-1]]:+.1f}; '
                     f'largest decrease {classes[ordered[0]]} {delta[i,ordered[0]]:+.1f}')
    lines += ['', 'Training metrics for augmented runs are measured on randomly transformed images.',
              'Lower online training accuracy can reflect a harder task and is not directly comparable to clean validation accuracy.',
              'No repeated seeds: no standard deviation or statistical significance is claimed.',
              'Elapsed times are measured sequentially on the same host but host load and clock speed can vary.',
              'The fully trained candidate was selected using validation; an independent test comparison remains for E6/E7.']
    (destination / 'analysis.txt').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print('\n'.join(lines), flush=True)
    return rows


def main():
    paths = [DIRECTORY / f'A{i}_screening' for i in range(5)]
    export_comparison(paths, NAMES, 10, 'screening')
    selection = DIRECTORY / 'selection.json'
    if selection.exists():
        selected = read_json(selection)['selected_scheme']
        full = DIRECTORY / f'{selected}_full'
        if (full / 'status.json').exists() and read_json(full / 'status.json')['state'] == 'completed':
            rows = export_comparison([ROOT / 'outputs/e0_screening', full],
                                     ['A0 Baseline', NAMES[int(selected[1:])]], 50, 'full_comparison')
            recommended = selected if rows[1]['val_accuracy'] > rows[0]['val_accuracy'] else 'A0'
            (DIRECTORY / 'recommendation.json').write_text(json.dumps(dict(
                recommended_scheme=recommended, validated_candidate=selected,
                reason='higher best validation accuracy at matched 50-epoch budget; tie favors no augmentation',
                delta_vs_A0_pp=rows[1]['delta_vs_A0_pp'],
                single_seed_only=True, test_evaluated=False), indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
