"""审计残差网络和 SE 消融实验，并比较相同训练预算的结果。"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from compare_e1 import load_run

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT/'outputs/e2'
STAGES = [[], [1], [2], [3], [1, 2, 3]]


def export(paths, labels, epochs, name):
    records = [load_run(path, epochs) for path in paths]
    controls = ['seed', 'channels', 'dropout', 'batch_size', 'learning_rate', 'momentum',
                'weight_decay', 'num_workers', 'num_threads', 'device', 'scheduler', 'loss',
                'augmentation', 'train_limit', 'val_limit', 'planned_epochs']
    base, base_config, metadata, _ = records[0]
    residual = records[1][0]
    assert base_config.get('model', 'baseline') == 'baseline'
    for i, (_, config, data, _) in enumerate(records):
        assert all(config[k] == base_config[k] for k in controls)
        assert data == metadata
        if i:
            assert config['model'] == 'residual' and config['se_reduction'] == 16
            scheme = int(labels[i].split()[0][1:])
            assert config['se_stages'] == STAGES[scheme]
    benchmark_path = DIRECTORY/'inference_benchmark.json'
    timings = {}
    if benchmark_path.exists():
        timings = {row['run_path']: row for row in json.loads(benchmark_path.read_text())['records']}
    rows = []
    for path, label, (summary, config, _, history) in zip(paths, labels, records):
        timing = timings.get(str(path.resolve()), {})
        rows.append(dict(scheme=label, run_path=str(path.resolve()), epochs=epochs,
                         model=config.get('model', 'baseline'), se_stages=str(config.get('se_stages', [])),
                         seed=config['seed'], augmentation=config['augmentation'],
                         best_epoch=summary['checkpoint_epoch'], val_accuracy=summary['accuracy'],
                         val_macro_f1=summary['macro_f1'], val_loss=summary['loss'],
                         delta_vs_CNN_pp=100*(summary['accuracy']-base['accuracy']),
                         delta_vs_S0_pp=100*(summary['accuracy']-residual['accuracy']),
                         parameters=summary['parameters'],
                         parameters_vs_CNN_percent=100*(summary['parameters']/base['parameters']-1),
                         total_epoch_seconds=summary['total_epoch_seconds'],
                         last_train_accuracy=float(history[-1]['train_accuracy']),
                         last_val_accuracy=float(history[-1]['val_accuracy']),
                         inference_median_batch_ms=timing.get('median_batch_ms', ''),
                         inference_amortized_ms_per_image=timing.get('median_amortized_ms_per_image', ''),
                         inference_images_per_second=timing.get('images_per_second', '')))
    destination = DIRECTORY/name
    destination.mkdir(parents=True, exist_ok=True)
    with (destination/'comparison.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    per_class = []
    for label, (summary, _, _, _) in zip(labels, records):
        for cnn, s0, current in zip(base['per_class'], residual['per_class'], summary['per_class']):
            per_class.append(dict(scheme=label, category=current['class'], accuracy=current['accuracy'],
                                  delta_vs_CNN_pp=100*(current['accuracy']-cnn['accuracy']),
                                  delta_vs_S0_pp=100*(current['accuracy']-s0['accuracy'])))
    with (destination/'per_class_comparison.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(per_class[0]))
        writer.writeheader()
        writer.writerows(per_class)
    fig, ax = plt.subplots(figsize=(10, 5))
    values = [row['val_accuracy']*100 for row in rows]
    ax.bar(labels, values)
    for i, value in enumerate(values):
        ax.text(i, value+0.5, f'{value:.2f}%', ha='center')
    ax.set(ylabel='最佳验证准确率 (%)', ylim=(0, 100),
           title=f'E2: 匹配 {epochs} 轮预算, 种子 2026, 水平翻转')
    plt.setp(ax.get_xticklabels(), rotation=15, ha='right')
    fig.tight_layout()
    fig.savefig(destination/'accuracy_comparison.png', dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for label, (_, _, _, history) in zip(labels, records):
        for ax, metric in zip(axes, ['accuracy', 'loss']):
            ax.plot([int(row['epoch']) for row in history],
                    [float(row[f'val_{metric}']) for row in history], label=label)
            ax.set(xlabel='轮次', ylabel=f'验证 {metric}')
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(destination/'validation_curves.png', dpi=160)
    plt.close(fig)
    delta = np.array([row['delta_vs_S0_pp'] for row in per_class]).reshape(len(labels), 10)
    bound = max(1, np.abs(delta).max())
    fig, ax = plt.subplots(figsize=(12, max(3, len(labels)*0.7)))
    im = ax.imshow(delta, cmap='RdBu', vmin=-bound, vmax=bound, aspect='auto')
    ax.set(xticks=range(10), xticklabels=[row['class'] for row in base['per_class']],
           yticks=range(len(labels)), yticklabels=labels,
           title=f'每类验证变化与 S0 对比 ({epochs} 轮次)')
    plt.setp(ax.get_xticklabels(), rotation=40, ha='right')
    for i in range(len(labels)):
        for j in range(10):
            ax.text(j, i, f'{delta[i,j]:+.1f}', ha='center', va='center', fontsize=8,
                    color='white' if abs(delta[i,j])>bound*0.6 else 'black')
    fig.colorbar(im, ax=ax, label='百分点')
    fig.tight_layout()
    fig.savefig(destination/'per_class_changes.png', dpi=160)
    plt.close(fig)
    lines = [f'E2 {name}: {epochs} 轮次, 种子 2026, 水平翻转。',
             '配置、划分和验证预测审计通过。无测试评估。', '']
    lines += [f'{row["scheme"]}: val={row["val_accuracy"]:.2%}, Macro-F1={row["val_macro_f1"]:.6f}, '
              f'最佳轮次={row["best_epoch"]}, 参数={row["parameters"]}, '
              f'与 S0 差异={row["delta_vs_S0_pp"]:+.2f}百分点, 时间={row["total_epoch_seconds"]:.1f}s'
              for row in rows]
    lines += ['', f'残差网络与普通 CNN 对比: {rows[1]["delta_vs_CNN_pp"]:+.2f} 个百分点。',
              '残差模型增加了投影快捷方式，并将第二个激活函数更改为加法后；参数计数不同。',
              'SE 变体共享主/快捷初始权重、数据划分和预算；仅 SE 放置不同。',
              '短预算位置排名可能会随着更多训练而变化。只有 S0 和选定的 SE 候选者才会接受完整训练。',
              '单一种子：无跨种子标准差或显著性声明。',
              '推理时序使用固定验证输入、8 个 CPU 线程、批次 128、5 次预热和 25 次测量批次。',
              '时间不包括预处理；摊销的每图像成本不是批大小为 1 的延迟。主机负载可能会变化。',
              '最佳检查点是根据验证选择的；最终独立测试仍在 E6/E7 中进行。']
    lines += ['', '与 S0 的类级别 SE 效果（百分点）：']
    classes = [item['class'] for item in residual['per_class']]
    for i in range(2, len(rows)):
        ordered = np.argsort(delta[i])
        lines.append(f'{labels[i]}: 最大增益 {classes[ordered[-1]]} {delta[i,ordered[-1]]:+.1f}; '
                     f'最大损失 {classes[ordered[0]]} {delta[i,ordered[0]]:+.1f}')
        extra = rows[i]['parameters']-rows[1]['parameters']
        lines.append(f'与 S0 的额外参数：{extra} ({100*extra/rows[1]["parameters"]:.2f}%).')
        if rows[i]['inference_median_batch_ms'] != '' and rows[1]['inference_median_batch_ms'] != '':
            latency_delta = 100*(rows[i]['inference_median_batch_ms']/rows[1]['inference_median_batch_ms']-1)
            lines.append(f'与 S0 的测量模型前向批次延迟变化：{latency_delta:+.2f}%.')
    lines += ['', '经过的训练时间诊断：']
    for label, (_, _, _, history) in zip(labels, records):
        times = np.array([float(row['epoch_time']) for row in history])
        median = float(np.median(times))
        lines.append(f'{label}: 中位数轮次 {median:.1f}s, 最长轮次 {times.max():.1f}s '
                     f'在第 {int(np.argmax(times))+1} 轮次。')
        if times.max() > 2*median:
            lines.append('异常长的经过时间轮次：总时间保留它；不要将整个时间差异归因于模型架构。')
    (destination/'analysis.txt').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print('\n'.join(lines), flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--screening-only', action='store_true')
    args = parser.parse_args()
    export([ROOT/'outputs/e1/A2_screening']+[DIRECTORY/f'S{i}_screening' for i in range(5)],
           ['M0 CNN', 'S0 Residual', 'S1 SE-stage1', 'S2 SE-stage2', 'S3 SE-stage3', 'S4 SE-all'], 10, 'screening')
    if args.screening_only:
        return
    selected = json.loads((DIRECTORY/'selection.json').read_text())['selected_scheme']
    rows = export([ROOT/'outputs/e1/A2_full', DIRECTORY/'S0_full', DIRECTORY/f'{selected}_full'],
                  ['M0 CNN', 'S0 Residual', f'{selected} Residual+SE'], 50, 'full_comparison')
    winner = max(rows, key=lambda row: (row['val_accuracy'], -row['parameters']))
    recommendation = dict(recommended_model=winner['scheme'], recommended_run=winner['run_path'],
                          chosen_se_candidate=selected, se_delta_vs_S0_pp=rows[2]['delta_vs_S0_pp'],
                          residual_delta_vs_CNN_pp=rows[1]['delta_vs_CNN_pp'],
                          single_seed_only=True, test_evaluated=False,
                          rule='max best validation accuracy at matched 50 epochs; tie favors fewer parameters')
    (DIRECTORY/'recommendation.json').write_text(json.dumps(recommendation, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
