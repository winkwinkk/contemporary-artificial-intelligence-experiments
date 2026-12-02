"""审计现有验证候选，测量推理性能并冻结 E7 的输入。

本阶段不使用优化器、训练循环或官方测试集划分。
"""
import csv
import hashlib
import json
import math
import platform
import shutil
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from compare_e1 import load_run
from models.model_factory import create_model
from utils.dataset import load_data
from utils.engine import run_epoch, seed_everything

OUT = ROOT/'outputs/e6'
CANDIDATES = [
    ('C0', 'Baseline', 'outputs/e0_screening', 'baseline', 'none', 'none', []),
    ('C1', 'CNN + Flip', 'outputs/e1/A2_full', 'baseline', 'flip', 'none', []),
    ('C2', 'Residual + Flip', 'outputs/e2/S0_full', 'residual', 'flip', 'none', []),
    ('C3', 'Residual + SE + Flip', 'outputs/e2/S4_full', 'residual', 'flip', 'none', [1, 2, 3]),
    ('C4', 'Residual + SE + Flip + Cosine', 'outputs/e3/T1_cosine', 'residual', 'flip', 'cosine', [1, 2, 3]),
]


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest() if hasattr(hashlib, 'file_digest') else hashlib.sha256(stream.read()).hexdigest()


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')


def save_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def verify_frozen(manifest):
    """重新运行时核验已提交的选择，不会悄悄替换选择结果。"""
    for item in manifest['evidence_files']:
        if digest(ROOT/item['path']) != item['sha256']:
            raise ValueError(f'Frozen evidence changed: {item["path"]}')
    for item in manifest['models']:
        if digest(ROOT/item['checkpoint']) != item['checkpoint_sha256']:
            raise ValueError(f'Frozen checkpoint changed: {item["checkpoint"]}')
    print('E6 freeze verified; selection and snapshots preserved. No test evaluation.', flush=True)


def training_cost_ledger():
    # 初筛轮次只统计一次；完整续训结果包含其原始训练历史。
    entries = [('E0', ROOT/'outputs/e0_screening', 0)]
    entries += [('E1', ROOT/f'outputs/e1/A{i}_screening', 0) for i in range(5)]
    entries += [('E1', ROOT/'outputs/e1/A2_full', 10)]
    entries += [('E2', ROOT/f'outputs/e2/S{i}_screening', 0) for i in range(5)]
    entries += [('E2', ROOT/f'outputs/e2/S{i}_full', 10) for i in [0, 4]]
    entries += [('E3', ROOT/'outputs/e3/T1_cosine', 0)]
    entries += [('E3', ROOT/f'outputs/e3/{label}_screening', 0) for label in ['R0', 'R1', 'R3']]
    rows = []
    for stage, path, skip in entries:
        with (path/'training_history.csv').open(encoding='utf-8', newline='') as stream:
            history = list(csv.DictReader(stream))
        if skip:
            source = path.with_name(path.name.replace('_full', '_screening'))
            with (source/'training_history.csv').open(encoding='utf-8', newline='') as stream:
                assert history[:skip] == list(csv.DictReader(stream))
        rows.append(dict(stage=stage, source_run=path.relative_to(ROOT).as_posix(),
                         counted_epoch_start=skip+1, counted_epoch_end=len(history),
                         new_epochs=len(history)-skip,
                         logged_epoch_seconds=sum(float(row['epoch_time']) for row in history[skip:])))
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    manifest_path = OUT/'frozen_models.json'
    if manifest_path.exists():
        audit = read_json(OUT/'audit.json')
        if digest(manifest_path) != audit['frozen_manifest_sha256']:
            raise ValueError('Frozen manifest changed since E6 audit')
        verify_frozen(read_json(manifest_path))
        return
    records = [load_run(ROOT/item[2], 50) for item in CANDIDATES]
    base_config, metadata = records[0][1:3]
    seed_everything(2026, 8)
    _, val, _, current_metadata = load_data(base_config)
    assert current_metadata == metadata and metadata['classes'] == val.dataset.dataset.classes
    assert len(val.dataset) == 5000
    shared = ['seed', 'channels', 'dropout', 'batch_size', 'learning_rate', 'momentum',
              'weight_decay', 'num_workers', 'num_threads', 'device', 'loss',
              'train_limit', 'val_limit', 'planned_epochs', 'split_file', 'dataset_info', 'data_dir']
    rows, sources, models, evidence = [], [], [], []
    evidence_paths = {ROOT/base_config['split_file'], ROOT/base_config['dataset_info']}
    for item, (summary, config, saved_metadata, history) in zip(CANDIDATES, records):
        cid, label, relative, architecture, augmentation, schedule, se_stages = item
        path = ROOT/relative
        assert all(config[key] == base_config[key] for key in shared)
        assert config['seed'] == 2026 and config['weight_decay'] == 0.0005
        assert saved_metadata == metadata and config['epochs'] == 50
        assert config.get('model', 'baseline') == architecture
        assert config['augmentation'] == augmentation and config['scheduler'] == schedule
        assert config.get('se_stages', []) == se_stages
        assert [int(row['epoch']) for row in history] == list(range(1, 51))
        checkpoint = torch.load(path/'best_model.pth', map_location='cpu', weights_only=False)
        assert checkpoint['epoch'] == checkpoint['best_epoch'] == summary['checkpoint_epoch']
        assert checkpoint['metadata'] == metadata
        assert all(checkpoint['config'][key] == config[key] for key in shared)
        for key in ['augmentation', 'scheduler', 'model', 'se_stages', 'se_reduction']:
            default = {'model': 'baseline', 'se_stages': [], 'se_reduction': 16}.get(key)
            assert checkpoint['config'].get(key, default) == config.get(key, default)
        assert math.isclose(checkpoint['best_accuracy'], summary['accuracy'], abs_tol=1e-12)
        assert math.isclose(checkpoint['best_loss'], summary['loss'], abs_tol=1e-7)
        assert len(checkpoint['history']) == checkpoint['epoch']
        for saved_row, logged in zip(checkpoint['history'], history):
            assert all(math.isclose(float(saved_row[key]), float(logged[key]), abs_tol=1e-10)
                       for key in saved_row)
        best_config = read_json(path/'best_config.json')
        assert best_config['best_epoch'] == summary['checkpoint_epoch']
        model = create_model(config).to(memory_format=torch.channels_last).eval()
        model.load_state_dict(checkpoint['model'], strict=True)
        assert sum(p.numel() for p in model.parameters()) == summary['parameters']
        fresh = run_epoch(model, val, torch.nn.CrossEntropyLoss(), torch.device('cpu'))
        with (path/'validation/validation_predictions.csv').open(encoding='utf-8', newline='') as stream:
            predictions = list(csv.DictReader(stream))
        assert fresh['targets'] == [int(row['true_class']) for row in predictions]
        assert fresh['predictions'] == [int(row['predicted_class']) for row in predictions]
        np.testing.assert_allclose(fresh['confidences'], [float(row['confidence']) for row in predictions], rtol=1e-6, atol=1e-7)
        assert fresh['accuracy'] == summary['accuracy']
        assert math.isclose(fresh['loss'], summary['loss'], abs_tol=1e-7)
        assert math.isclose(f1_score(fresh['targets'], fresh['predictions'], average='macro'), summary['macro_f1'], abs_tol=1e-12)
        for i, entry in enumerate(summary['per_class']):
            targets, predicted = np.array(fresh['targets']), np.array(fresh['predictions'])
            correct = int(((targets == i) & (predicted == i)).sum())
            assert entry['class'] == metadata['classes'][i]
            assert entry['total'] == 500 and entry['correct'] == correct and entry['accuracy'] == correct/500
        times = [float(row['epoch_time']) for row in history]
        assert math.isclose(sum(times), summary['total_epoch_seconds'], abs_tol=1e-6)
        rows.append(dict(candidate=cid, label=label, source_run=relative, epochs=50, seed=2026,
                         architecture=architecture, augmentation=augmentation, scheduler=schedule,
                         weight_decay=config['weight_decay'], best_epoch=checkpoint['epoch'],
                         val_accuracy=summary['accuracy'], val_macro_f1=summary['macro_f1'], val_loss=summary['loss'],
                         delta_vs_C0_pp=100*(summary['accuracy']-records[0][0]['accuracy']),
                         parameters=summary['parameters'], logged_train_val_seconds=sum(times),
                         median_epoch_seconds=statistics.median(times),
                         anomalous_time_epochs=json.dumps([int(row['epoch']) for row in history
                            if float(row['epoch_time']) > 2*statistics.median(times)]),
                         checkpoint_sha256=digest(path/'best_model.pth'),
                         fresh_validation_predictions_match=True, test_evaluated=False))
        sources.append(dict(candidate=cid, source_run=relative, config=config,
                            best_checkpoint=f'{relative}/best_model.pth', evaluation_split='validation'))
        evidence_paths.update(path/name for name in ['best_model.pth', 'config.json', 'best_config.json',
            'data_metadata.json', 'summary.json', 'status.json', 'training_history.csv',
            'validation/validation_predictions.csv', 'validation/confusion_matrix.csv'])
        models.append(model)
        print(f'{cid}: best checkpoint epoch {checkpoint["epoch"]}, 5000 validation predictions reproduced, accuracy={fresh["accuracy"]:.2%}', flush=True)

    # 对五组候选使用同一份内存归一化批次和相同计时协议。
    images = torch.stack([val.dataset[i][0] for i in range(128)]).contiguous(memory_format=torch.channels_last)
    benchmark = []
    for row, model in zip(rows, models):
        with torch.inference_mode():
            for _ in range(5):
                model(images)
            elapsed = []
            for _ in range(25):
                start = time.perf_counter()
                model(images)
                elapsed.append(time.perf_counter()-start)
        median = statistics.median(elapsed)
        result = dict(candidate=row['candidate'], batch_size=128, warmup_batches=5, measured_batches=25,
                      median_batch_ms=median*1000, p95_batch_ms=float(np.percentile(elapsed, 95))*1000,
                      median_amortized_ms_per_image=median*1000/128, images_per_second=128/median)
        benchmark.append(result)
        row.update(inference_median_batch_ms=result['median_batch_ms'], inference_images_per_second=result['images_per_second'])
        print(f'{row["candidate"]}: CPU forward median {median*1000:.2f} ms/batch', flush=True)
    save_json(OUT/'inference_benchmark.json', dict(device='cpu', threads=8, torch=torch.__version__,
        platform=platform.platform(), input_source='first 128 fixed validation indices',
        input_sha256=hashlib.sha256(images.numpy().tobytes()).hexdigest(),
        timing_scope='forward only; excludes preprocessing and loading; channels_last; eval; inference_mode',
        note='Same-session sequential measurements. Host variation remains; amortized image time is not batch-1 latency.',
        test_evaluated=False, records=benchmark))
    chosen = max(range(5), key=lambda i: (rows[i]['val_accuracy'], -rows[i]['val_loss'], -i))
    save_csv(OUT/'comparison.csv', rows)
    save_json(OUT/'sources.json', sources)
    class_rows = [dict(candidate=item[0], **entry) for item, record in zip(CANDIDATES, records) for entry in record[0]['per_class']]
    save_csv(OUT/'per_class_validation.csv', class_rows)
    ledger = training_cost_ledger()
    save_csv(OUT/'training_cost_ledger.csv', ledger)
    save_json(OUT/'training_cost_summary.json', dict(new_epochs_in_e6=0,
        e0_to_e3_unique_epochs=sum(row['new_epochs'] for row in ledger),
        e0_to_e3_logged_epoch_seconds=sum(row['logged_epoch_seconds'] for row in ledger),
        note='Continuation prefixes counted once. Includes screens and logged waits; excludes smoke runs, auditing, inference benchmarking, startup and export.'))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, key, ylabel in zip(axes, ['val_accuracy', 'inference_median_batch_ms'], ['Best validation accuracy (%)', 'CPU forward ms / 128 images']):
        values = [row[key]*(100 if key == 'val_accuracy' else 1) for row in rows]
        ax.bar([row['candidate'] for row in rows], values)
        for i, value in enumerate(values):
            ax.text(i, value+max(values)*0.015, f'{value:.2f}', ha='center')
        ax.set(ylabel=ylabel, ylim=(0, max(values)*1.12))
    fig.suptitle('E6: reused 50-epoch candidates, seed 2026; validation only')
    fig.tight_layout()
    fig.savefig(OUT/'comparison.png', dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for item, record in zip(CANDIDATES, records):
        history = record[3]
        for ax, metric in zip(axes, ['accuracy', 'loss']):
            ax.plot(range(1, 51), [float(row[f'val_{metric}']) for row in history], label=item[0])
            ax.set(xlabel='Epoch', ylabel=f'Validation {metric}')
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(OUT/'validation_curves.png', dpi=160)
    plt.close(fig)

    frozen = []
    for role, i in [('baseline', 0), ('final', chosen)]:
        row, config = rows[i], records[i][1]
        target = OUT/f'{role}_best_model.pth'
        temporary = target.with_suffix('.tmp')
        shutil.copyfile(ROOT/row['source_run']/'best_model.pth', temporary)
        assert digest(temporary) == row['checkpoint_sha256']
        temporary.replace(target)
        frozen.append(dict(role=role, candidate=row['candidate'], source_run=row['source_run'],
            checkpoint=target.relative_to(ROOT).as_posix(), checkpoint_sha256=row['checkpoint_sha256'],
            checkpoint_epoch=row['best_epoch'], config=config,
            validation=dict(accuracy=row['val_accuracy'], macro_f1=row['val_macro_f1'], loss=row['val_loss']),
            preprocessing=dict(input_size=[3, 32, 32], operations=['ToTensor', 'Normalize'],
                mean=metadata['mean'], std=metadata['std'], normalization_source=metadata['normalization_source'],
                random_augmentation=False)))
    for path in sorted(evidence_paths):
        evidence.append(dict(path=path.relative_to(ROOT).as_posix(), sha256=digest(path)))
    for name in ['comparison.csv', 'sources.json', 'per_class_validation.csv', 'training_cost_ledger.csv',
                 'training_cost_summary.json', 'inference_benchmark.json']:
        evidence.append(dict(path=f'outputs/e6/{name}', sha256=digest(OUT/name)))
    manifest = dict(schema_version=1, stage='E6', state='frozen',
        frozen_at_utc=datetime.now(timezone.utc).isoformat(),
        selection_rule='max validation accuracy; tie min validation loss; then candidate order C0-C4',
        selected_candidate=rows[chosen]['candidate'], classes=metadata['classes'],
        split_file=base_config['split_file'], split_sha256=digest(ROOT/base_config['split_file']),
        models=frozen, evidence_files=evidence, test_evaluated=False,
        e7_protocol=dict(dataset='CIFAR-10 official test partition', samples=10000,
            model_roles=['baseline', 'final'], batch_size=128, device='cpu', num_threads=8, num_workers=0,
            mode='eval', random_augmentation=False, test_time_augmentation=False,
            loss='ordinary cross entropy', metrics=['accuracy', 'macro_f1', 'per_class_accuracy', 'confusion_matrix'],
            confusion_matrix_rows='true class', confusion_matrix_columns='predicted class',
            save_predictions=True, retraining=False, refit_on_train_plus_validation=False,
            test_results_may_change_selection=False,
            grad_cam='Separate gradient-enabled explanation pass; never updates weights or model selection.'))
    lines = ['# E6 综合验证与冻结结果', '', '五组均复用 50 轮实际结果；本阶段没有新增训练或测试集评价。', '',
        '| 候选 | 验证 Accuracy | Macro-F1 | 最佳轮次 | 参数量 | 同批次推理 ms/128张 |',
        '| --- | --- | --- | --- | --- | --- |']
    lines += [f'| {r["candidate"]} | {r["val_accuracy"]:.2%} | {r["val_macro_f1"]:.6f} | {r["best_epoch"]} | {r["parameters"]:,} | {r["inference_median_batch_ms"]:.2f} |' for r in rows]
    lines += ['', f'最终选择 **{rows[chosen]["candidate"]}**，相对 C0 验证准确率提高 {rows[chosen]["delta_vs_C0_pp"]:.2f} 个百分点。',
        '选择以验证 Accuracy 为主、平局取较低验证 Loss；Macro-F1 和成本作为补充讨论。',
        '已从每组最佳权重重新计算 5,000 张验证预测，标签、预测、置信度、Loss 和 Macro-F1 与保存结果一致。',
        '', 'Baseline 与最终模型已复制为独立快照，并在 frozen_models.json 中记录 SHA-256、配置、预处理、类别顺序及后续测试协议。',
        '再次执行本脚本仅验证已冻结证据，不自动重新选择或覆盖权重。E7 应先核验冻结哈希。',
        '', '局限：单种子；初筛不代表充分训练结论；逐步改进链不是完整交互消融；WD=0 有短预算收益但未充分验证。',
        'SE 的充分对照限于固定学习率，不推断在 Cosine 下仍有相同独立贡献。',
        '训练原始耗时含主机停顿，推理为本次统一测量，不能把时期差异归因于方法本身。',
        '早停仍是日志回放模拟，不作为实际模型组件。当前未获得测试 Accuracy，下一阶段为 E7。']
    (OUT/'analysis.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    # 所有验证审计、成本统计和快照均成功后才提交冻结结果。
    save_json(manifest_path, manifest)
    verify_frozen(manifest)
    save_json(OUT/'audit.json', dict(state='passed', candidates=5, validation_samples_per_candidate=5000,
        checkpoint_predictions_reproduced=True, source_configs_metadata_history_verified=True,
        selected_candidate=rows[chosen]['candidate'], snapshots_verified=True,
        new_training_epochs=0, test_evaluated=False, frozen_manifest_sha256=digest(manifest_path)))
    save_json(OUT/'status.json', dict(state='completed', scope='E6 audit and model freeze',
        selected_candidate=rows[chosen]['candidate'], new_training_epochs=0, test_evaluated=False, next_stage='E7'))
    print(f'E6 completed: {rows[chosen]["candidate"]} frozen; no test evaluation.', flush=True)


if __name__ == '__main__':
    main()
