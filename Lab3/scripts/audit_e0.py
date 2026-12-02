"""核验已完成的 E0 实验产物，并写出简明的验证分析。"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='outputs/e0_screening')
    args = parser.parse_args()
    directory = ROOT / args.output
    summary = json.loads((directory / 'summary.json').read_text(encoding='utf-8'))
    status = json.loads((directory / 'status.json').read_text(encoding='utf-8'))
    config = json.loads((directory / 'config.json').read_text(encoding='utf-8'))
    with (directory / 'training_history.csv').open(encoding='utf-8', newline='') as source:
        history = list(csv.DictReader(source))
    with (directory / 'validation/validation_predictions.csv').open(encoding='utf-8', newline='') as source:
        predictions = list(csv.DictReader(source))
    truth = [int(row['true_class']) for row in predictions]
    predicted = [int(row['predicted_class']) for row in predictions]
    indices = [int(row['original_train_index']) for row in predictions]
    cm = np.loadtxt(directory / 'validation/confusion_matrix.csv', delimiter=',', skiprows=1, dtype=int)
    with np.load(ROOT / config['split_file']) as split:
        assert np.array_equal(indices, split['val']), 'Prediction order differs from saved split'
    assert status['state'] == 'completed'
    assert len(history) == status['completed_epochs'] == config['epochs'] == summary['completed_epochs']
    assert [int(row['epoch']) for row in history] == list(range(1, len(history) + 1))
    assert len(predictions) == 5000 and np.all(cm.sum(axis=1) == 500)
    assert np.array_equal(cm, confusion_matrix(truth, predicted, labels=range(10)))
    selected = max(history, key=lambda row: (float(row['val_accuracy']), -float(row['val_loss'])))
    assert int(selected['epoch']) == summary['checkpoint_epoch'] == status['best_epoch']
    assert cm.trace() / 5000 == summary['accuracy'] == float(selected['val_accuracy'])
    assert np.isclose(summary['macro_f1'], f1_score(truth, predicted, average='macro'))
    assert not summary['test_evaluated'] and not status['test_evaluated']
    for row in history:
        assert float(row['learning_rate']) == config['learning_rate']
        assert all(np.isfinite(float(value)) for value in row.values())
    classes = [row['class'] for row in summary['per_class']]
    pairs = sorted(((int(cm[i, j]), i, j) for i in range(10) for j in range(10) if i != j), reverse=True)[:5]
    seconds = sum(float(row['epoch_time']) for row in history)
    best = summary['checkpoint_epoch']
    last = history[-1]
    lines = [
        'E0 validation analysis',
        f'Run type: {summary["run_kind"]}; completed epochs: {len(history)}',
        f'Parameters: {summary["parameters"]:,}',
        f'Best epoch: {best}; validation accuracy: {summary["accuracy"]:.4%}',
        f'Validation Macro-F1: {summary["macro_f1"]:.6f}; loss: {summary["loss"]:.6f}',
        f'Last epoch: train accuracy {float(last["train_accuracy"]):.4%}, '
        f'validation accuracy {float(last["val_accuracy"]):.4%}',
        f'Total epoch compute: {seconds:.1f}s ({seconds/3600:.2f}h); excludes startup and plotting.',
        'Test set evaluated: no', '', 'Validation per-class accuracy:',
    ]
    lines += [f'{row["class"]}: {row["correct"]}/{row["total"]} = {row["accuracy"]:.2%}'
              for row in summary['per_class']]
    lines += ['', 'Largest directed validation confusions:']
    lines += [f'{classes[i]} -> {classes[j]}: {count}/500 ({count/500:.2%} of true class)'
              for count, i, j in pairs]
    lines += ['', 'Interpretation limits:',
              'Training accuracy is an online training-mode metric; validation uses the epoch-end eval model.',
              'A late training/validation gap may suggest overfitting, but batch normalization and model timing also differ.',
              'Confusion counts alone do not establish visual causes. Inspect misclassified_samples.png before proposing hypotheses.',
              'One seed does not quantify run-to-run uncertainty. The best epoch is selected on validation, not test.',
              'Artifact audit: passed.']
    (directory / 'validation_analysis.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
