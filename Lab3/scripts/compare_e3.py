"""E3 对照比较以及明确的回溯式早停日志回放。"""
import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.training_strategies import replay_early_stopping
from compare_e1 import load_run

DIRECTORY = ROOT/'outputs/e3'
CONTROLS = ['seed', 'channels', 'dropout', 'batch_size', 'learning_rate', 'momentum',
            'num_workers', 'num_threads', 'device', 'loss', 'augmentation', 'model',
            'se_stages', 'se_reduction', 'train_limit', 'val_limit', 'planned_epochs']


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2), encoding='utf-8')


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def export_comparison(paths, labels, epochs, variable, name):
    records = [load_run(path, epochs) for path in paths]
    baseline, config, metadata, _ = records[0]
    controlled = CONTROLS + (['scheduler'] if variable == 'weight_decay' else ['weight_decay'])
    for summary, candidate, data, history in records:
        assert data == metadata
        assert all(candidate[key] == config[key] for key in controlled)
        assert summary['parameters'] == baseline['parameters'] == 1202150
        assert len(history) == epochs and [int(row['epoch']) for row in history] == list(range(1, epochs+1))
        assert candidate['weight_decay'] >= 0
        for row in history:
            epoch = int(row['epoch'])
            expected = 0.1 if candidate['scheduler'] == 'none' else 0.001+0.099*(1+math.cos(math.pi*(epoch-1)/50))/2
            assert math.isclose(float(row['learning_rate']), expected, rel_tol=1e-10, abs_tol=1e-12)
    rows, class_rows = [], []
    for path, label, (summary, candidate, _, history) in zip(paths, labels, records):
        tail = [float(row['val_accuracy']) for row in history[-10:]]
        times = [float(row['epoch_time']) for row in history]
        median_time = statistics.median(times)
        rows.append(dict(scheme=label, source_run=str(path.resolve()), epochs=epochs,
                         scheduler=candidate['scheduler'], weight_decay=candidate['weight_decay'],
                         seed=candidate['seed'], best_epoch=summary['checkpoint_epoch'],
                         best_val_accuracy=summary['accuracy'], val_macro_f1=summary['macro_f1'],
                         val_loss=summary['loss'], delta_vs_reference_pp=100*(summary['accuracy']-baseline['accuracy']),
                         last_val_accuracy=float(history[-1]['val_accuracy']),
                         last_val_loss=float(history[-1]['val_loss']),
                         last10_val_accuracy_mean=statistics.mean(tail),
                         last10_val_accuracy_range_pp=100*(max(tail)-min(tail)),
                         elapsed_epoch_seconds=summary['total_epoch_seconds'],
                         median_epoch_seconds=median_time,
                         anomalous_elapsed_epochs=json.dumps([i+1 for i, value in enumerate(times) if value > 2*median_time]),
                         test_evaluated=False))
        for base_class, current in zip(baseline['per_class'], summary['per_class']):
            class_rows.append(dict(scheme=label, category=current['class'], accuracy=current['accuracy'],
                                   delta_vs_reference_pp=100*(current['accuracy']-base_class['accuracy'])))
    destination = DIRECTORY/name
    destination.mkdir(parents=True, exist_ok=True)
    write_csv(destination/'comparison.csv', rows)
    write_csv(destination/'per_class_comparison.csv', class_rows)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for label, (_, _, _, history) in zip(labels, records):
        for ax, metric in zip(axes, ['accuracy', 'loss']):
            ax.plot([int(row['epoch']) for row in history], [float(row[f'val_{metric}']) for row in history], label=label)
            ax.set(xlabel='Epoch', ylabel=f'Validation {metric}')
            ax.grid(alpha=0.2)
    axes[0].legend(fontsize=8)
    fig.suptitle(f'E3 {name}: matched {epochs}-epoch budgets, seed 2026')
    fig.tight_layout()
    fig.savefig(destination/'validation_curves.png', dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    values = [row['best_val_accuracy']*100 for row in rows]
    ax.bar(labels, values)
    for i, value in enumerate(values):
        ax.text(i, value+0.5, f'{value:.2f}%', ha='center')
    ax.set(ylabel='Best validation accuracy (%)', ylim=(0, 100), title=f'E3 {name}: {epochs} epochs')
    fig.tight_layout()
    fig.savefig(destination/'accuracy_comparison.png', dpi=160)
    plt.close(fig)
    if variable == 'scheduler':
        fig, ax = plt.subplots(figsize=(7, 4))
        for label, (_, _, _, history) in zip(labels, records):
            ax.plot([int(row['epoch']) for row in history], [float(row['learning_rate']) for row in history], label=label)
        ax.set(xlabel='Epoch', ylabel='Learning rate actually used')
        ax.legend()
        fig.tight_layout()
        fig.savefig(destination/'learning_rates.png', dpi=160)
        plt.close(fig)
    deltas = np.array([row['delta_vs_reference_pp'] for row in class_rows]).reshape(len(labels), 10)
    limit = max(1, np.abs(deltas).max())
    fig, ax = plt.subplots(figsize=(12, max(3, len(labels)*0.8)))
    im = ax.imshow(deltas, cmap='RdBu', vmin=-limit, vmax=limit, aspect='auto')
    ax.set(xticks=range(10), xticklabels=[item['class'] for item in baseline['per_class']],
           yticks=range(len(labels)), yticklabels=labels, title='Per-class validation change vs reference')
    plt.setp(ax.get_xticklabels(), rotation=40, ha='right')
    for i in range(len(labels)):
        for j in range(10):
            ax.text(j, i, f'{deltas[i,j]:+.1f}', ha='center', va='center', fontsize=8,
                    color='white' if abs(deltas[i,j]) > limit*0.6 else 'black')
    fig.colorbar(im, ax=ax, label='Percentage points')
    fig.tight_layout()
    fig.savefig(destination/'per_class_changes.png', dpi=160)
    plt.close(fig)
    lines = [f'E3 {name}: matched {epochs}-epoch budgets; all validation metrics.',
             'Controlled configurations, saved split, predictions, confusion matrices and LR trajectories audited.', '']
    lines += [f'{row["scheme"]}: best val={row["best_val_accuracy"]:.2%}, '
              f'Macro-F1={row["val_macro_f1"]:.6f}, epoch={row["best_epoch"]}, '
              f'delta={row["delta_vs_reference_pp"]:+.2f}pp, '
              f'last-10 mean={row["last10_val_accuracy_mean"]:.2%}, '
              f'last-10 range={row["last10_val_accuracy_range_pp"]:.2f}pp, '
              f'logged elapsed={row["elapsed_epoch_seconds"]:.1f}s, '
              f'time-outlier epochs={row["anomalous_elapsed_epochs"]}' for row in rows]
    lines += ['', 'Last-10 statistics describe within-run epoch behavior, not across-seed uncertainty.',
              'Single seed: no significance or cross-seed standard deviation is claimed.',
              'Logged elapsed time retains waits/outliers; it does not isolate pure model computation.',
              'Weight-decay short-budget rankings are not 50-epoch results or definitive optimum coefficients.',
              'Augmented online train accuracy and clean validation accuracy measure different input conditions.',
              'No test evaluation. Conditional extensions have not been run.']
    (destination/'analysis.txt').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print('\n'.join(lines), flush=True)
    return records, rows


def export_replay(records, paths, labels):
    destination = DIRECTORY/'early_stopping_replay'
    destination.mkdir(exist_ok=True)
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, record, path, label in zip(axes, records, paths, labels):
        history = record[3]
        result = dict(scheme=label, source_run=str(path.resolve()), **replay_early_stopping(history, 8, 0))
        rows.append(result)
        ax.plot([int(row['epoch']) for row in history], [float(row['val_loss']) for row in history])
        ax.axvline(result['simulated_stop_epoch'], linestyle='--', color='red', label='Simulated stop')
        ax.set(xlabel='Epoch', ylabel='Validation loss', title=label)
        ax.legend()
    fig.suptitle('Retrospective early-stop simulation: patience=8, min_delta=0 (not actual training)')
    fig.tight_layout()
    fig.savefig(destination/'simulated_stopping_points.png', dpi=160)
    plt.close(fig)
    write_json(destination/'simulation.json', rows)
    write_csv(destination/'simulation.csv', [dict(row, anomalous_elapsed_epochs=json.dumps(row['anomalous_elapsed_epochs'])) for row in rows])
    lines = ['RETROSPECTIVE LOG REPLAY ONLY. No training was stopped and no model checkpoint was reconstructed.',
             'Monitor val_loss, strict improvement, patience=8, min_delta=0.',
             'Select max validation accuracy (tie: lower loss) within the observed prefix, never from future epochs.', '']
    lines += [f'{row["scheme"]}: simulated stop={row["simulated_stop_epoch"]}, '
              f'triggered={row["triggered"]}, prefix best={row["prefix_best_val_accuracy"]:.2%} '
              f'at epoch {row["prefix_best_accuracy_epoch"]}, '
              f'loss vs full={row["accuracy_loss_vs_full_pp"]:.2f}pp, '
              f'hypothetical saved epochs={row["simulated_saved_epochs"]}, '
              f'estimated avoided logged time={row["estimated_avoided_elapsed_seconds"]:.1f}s, '
              f'elapsed outliers={row["anomalous_elapsed_epochs"]}' for row in rows]
    lines += ['', 'Avoided time is an estimate from recorded elapsed epochs, not actual savings; outliers can inflate it.',
              'No prefix Macro-F1/confusion matrix or model weights are inferred from the logs.',
              'A real early-stop model requires its corresponding saved checkpoint or an independent training run.']
    (destination/'analysis.txt').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print('\n'.join(lines), flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--scheduler-only', action='store_true')
    args = parser.parse_args()
    paths = [ROOT/'outputs/e2/S4_full', DIRECTORY/'T1_cosine']
    records, scheduler_rows = export_comparison(paths, ['T0 Fixed (reused)', 'T1 Cosine'], 50, 'scheduler', 'scheduler_comparison')
    assert records[0][1]['scheduler'] == 'none' and records[1][1]['scheduler'] == 'cosine'
    assert records[1][1]['cosine_t_max'] == 50 and records[1][1]['cosine_eta_min'] == 0.001
    checkpoint = torch.load(paths[1]/'last_model.pth', map_location='cpu', weights_only=False)
    assert checkpoint['scheduler']['last_epoch'] == 50
    assert checkpoint['scheduler']['T_max'] == 50 and checkpoint['scheduler']['eta_min'] == 0.001
    assert math.isclose(checkpoint['optimizer']['param_groups'][0]['lr'], 0.001, abs_tol=1e-12)
    replay = export_replay(records, paths, ['T0 Fixed', 'T1 Cosine'])
    if args.scheduler_only:
        return
    wd_paths = [ROOT/'outputs/e2/S4_screening', DIRECTORY/'R0_screening', DIRECTORY/'R1_screening', DIRECTORY/'R3_screening']
    wd_records, wd_rows = export_comparison(wd_paths, ['R2 WD=5e-4 (reused)', 'R0 WD=0', 'R1 WD=1e-4', 'R3 WD=1e-3'],
                                           10, 'weight_decay', 'weight_decay_screening')
    for record, value in zip(wd_records, [0.0005, 0, 0.0001, 0.001]):
        assert record[1]['scheduler'] == 'none' and record[1]['weight_decay'] == value
    preferred = max(scheduler_rows, key=lambda row: (row['best_val_accuracy'], -row['val_loss']))
    screening_winner = max(wd_rows, key=lambda row: (row['best_val_accuracy'], -row['val_loss']))
    write_json(DIRECTORY/'recommendation.json', dict(
        preferred_validated_schedule=preferred['scheduler'], preferred_50_epoch_run=preferred['source_run'],
        best_val_accuracy=preferred['best_val_accuracy'],
        weight_decay_currently_retained=0.0005,
        wd_screening_winner=screening_winner['weight_decay'],
        wd_screening_delta_pp=screening_winner['delta_vs_reference_pp'],
        wd_followup_candidate_run=screening_winner['source_run'],
        wd_followup_requirement='If further budget is allocated, continue the screening winner to 50 epochs with fixed LR and compare against T0 before combining with cosine.',
        retained_configuration_basis='Only the matched 50-epoch scheduler comparison validates this retained configuration; WD alternatives remain screening results.',
        wd_50_epoch_improvement_not_established=True,
        extensions_not_run=['StepLR', 'WD full continuation', 'combined strategy', 'actual early stopping', 'multiple seeds'],
        single_seed_only=True, test_evaluated=False))
    new_rows = [scheduler_rows[1], *wd_rows[1:]]
    assert sum(row['epochs'] for row in new_rows) == 80
    with (ROOT/'outputs/experiment_summary.csv').open(encoding='utf-8', newline='') as f:
        registry = list(csv.DictReader(f))
    for row in new_rows:
        matching = [entry for entry in registry if Path(entry['run_path']).resolve() == Path(row['source_run']).resolve()]
        assert len(matching) == 1
        assert not matching[0]['test_acc'] and not matching[0]['test_macro_f1']
        assert int(matching[0]['completed_epochs']) == row['epochs']
    write_json(DIRECTORY/'audit.json', dict(core_new_epochs=80, scheduler_state_verified=True,
               new_logged_epoch_seconds=sum(row['elapsed_epoch_seconds'] for row in new_rows),
               new_runs_elapsed=[dict(source_run=row['source_run'], epochs=row['epochs'],
                   logged_seconds=row['elapsed_epoch_seconds'], median_epoch_seconds=row['median_epoch_seconds'],
                   anomalous_elapsed_epochs=json.loads(row['anomalous_elapsed_epochs'])) for row in new_rows],
               elapsed_time_note='Raw logged train/validation times include waits; not isolated computation or total wall-clock task duration.',
               registry_entries_verified=len(new_rows), registry_test_scores_empty=True,
               reference_50_epochs_reused=str(paths[0]), reference_10_epochs_reused=str(wd_paths[0]),
               early_stop_record_type='log_replay_simulation', test_evaluated=False,
               best_cosine_accuracy=records[1][0]['accuracy'],
               simulations=len(replay), controlled_comparisons='passed'))


if __name__ == '__main__':
    main()
