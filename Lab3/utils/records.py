"""每个真实实验保存一条可比记录；不包含冒烟运行。"""
import csv

from .dataset import ROOT


def record_experiment(directory, config, summary):
    if summary['run_kind'] == 'smoke':
        return
    path = ROOT / 'outputs' / 'experiment_summary.csv'
    row = {
        'experiment_id': directory.name, 'run_path': str(directory.resolve()),
        'stage': config['experiment'], 'run_kind': summary['run_kind'],
        'model': ('BaselineCNN' if config.get('model', 'baseline') == 'baseline' else
                  f'ResidualCNN_SE{config.get("se_stages", [])}'),
        'seed': config['seed'], 'augmentation': config['augmentation'], 'optimizer': 'SGD',
        'scheduler': config.get('scheduler', 'none'),
        'learning_rate': config['learning_rate'], 'momentum': config['momentum'],
        'weight_decay': config['weight_decay'], 'batch_size': config['batch_size'],
        'completed_epochs': summary['completed_epochs'], 'loss': config['loss'],
        'best_epoch': summary['checkpoint_epoch'], 'best_val_acc': summary['accuracy'],
        'val_macro_f1': summary['macro_f1'], 'test_acc': '', 'test_macro_f1': '',
        'parameters': summary['parameters'], 'total_epoch_seconds': summary['total_epoch_seconds'],
    }
    records = []
    if path.exists():
        with path.open(encoding='utf-8', newline='') as source:
            records = [existing for existing in csv.DictReader(source)
                       if existing['run_path'] != row['run_path']]
            for existing in records:
                existing.setdefault('scheduler', 'none')
    records.append(row)
    temporary = path.with_suffix('.tmp')
    with temporary.open('w', encoding='utf-8', newline='') as output:
        writer = csv.DictWriter(output, fieldnames=list(row))
        writer.writeheader()
        writer.writerows(records)
    temporary.replace(path)
