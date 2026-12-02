"""显式导出测试指标；不会覆盖验证集记录。"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, f1_score


def summarize_predictions(targets, predictions, classes):
    targets, predictions = np.asarray(targets), np.asarray(predictions)
    n = len(classes)
    if targets.ndim != 1 or predictions.shape != targets.shape or not len(targets):
        raise ValueError('Need equal nonempty one-dimensional labels')
    if not np.isin(targets, np.arange(n)).all() or not np.isin(predictions, np.arange(n)).all():
        raise ValueError('Label outside declared class order')
    cm = confusion_matrix(targets, predictions, labels=np.arange(n))
    totals = cm.sum(axis=1)
    per_class = [dict(class_name=name, correct=int(cm[i, i]), total=int(totals[i]),
                      accuracy=float(cm[i, i]/totals[i]) if totals[i] else None)
                 for i, name in enumerate(classes)]
    return dict(samples=len(targets), correct=int(cm.trace()), accuracy=float(cm.trace()/len(targets)),
                macro_f1=float(f1_score(targets, predictions, labels=list(range(n)), average='macro', zero_division=0)),
                per_class=per_class), cm


def export_test(result, classes, directory, model_record):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    summary, cm = summarize_predictions(result['targets'], result['predictions'], classes)
    assert summary['samples'] == 10000 and all(row['total'] == 1000 for row in summary['per_class'])
    assert summary['accuracy'] == result['accuracy']
    confidence = np.asarray(result['confidences'])
    assert len(confidence) == 10000 and np.isfinite(confidence).all() and ((confidence >= 0) & (confidence <= 1)).all()
    summary.update(evaluation_split='test', test_evaluated=True, role=model_record['role'],
                   candidate=model_record['candidate'], checkpoint_epoch=model_record['checkpoint_epoch'],
                   checkpoint_sha256=model_record['checkpoint_sha256'], loss=result['loss'],
                   evaluation_seconds=result['seconds'])
    (directory/'metrics.json').write_text(json.dumps(summary, indent=2)+'\n', encoding='utf-8')
    with (directory/'predictions.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['test_index', 'true_class', 'predicted_class', 'confidence'])
        writer.writerows(zip(range(10000), result['targets'], result['predictions'], confidence))
    with (directory/'per_class_accuracy.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary['per_class'][0]))
        writer.writeheader()
        writer.writerows(summary['per_class'])
    np.savetxt(directory/'confusion_matrix.csv', cm, delimiter=',', fmt='%d', header=','.join(classes), comments='')
    np.savetxt(directory/'confusion_matrix_normalized.csv', cm/1000, delimiter=',', fmt='%.6f', header=','.join(classes), comments='')
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(cm, cmap='Blues')
    ax.set(xticks=range(10), yticks=range(10), xticklabels=classes, yticklabels=classes,
           xlabel='Predicted class', ylabel='True class', title=f'{model_record["role"]} ({model_record["candidate"]}): official test, n=10000')
    plt.setp(ax.get_xticklabels(), rotation=45, ha='right')
    for i in range(10):
        for j in range(10):
            ax.text(j, i, str(cm[i, j]), ha='center', va='center', fontsize=8,
                    color='white' if cm[i, j] > cm.max()/2 else 'black')
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(directory/'confusion_matrix.png', dpi=160)
    plt.close(fig)
    return summary, cm
