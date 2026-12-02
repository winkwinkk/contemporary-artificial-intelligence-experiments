"""仅评估一次 E6 冻结的模型对，并解释固定的代表性测试案例。"""
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision.datasets import CIFAR10
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from run_e6 import digest, read_json, save_csv, save_json, verify_frozen
from models.model_factory import create_model
from utils.engine import run_epoch, seed_everything
from utils.gradcam import grad_cam
from utils.test_evaluation import export_test, summarize_predictions

OUT = ROOT/'outputs/e7'


def choose_cases(targets, baseline, final):
    """按照固定索引顺序选择案例，同等包含提升和退步案例。"""
    b, f = baseline == targets, final == targets
    masks = [('corrected', ~b & f), ('both_wrong', ~b & ~f),
             ('regressed', b & ~f), ('both_correct', b & f)]
    groups = {name: np.flatnonzero(mask).tolist() for name, mask in masks}
    errors, cams = [], []
    for name, indices in groups.items():
        errors += [dict(test_index=i, group=name) for i in indices[:2]]
        cams += [dict(test_index=i, group=name) for i in indices[:1]]
    selected = {row['test_index'] for row in errors}
    for i in np.flatnonzero(~f):
        if len(errors) >= 10:
            break
        if int(i) not in selected:
            name = 'both_wrong' if not b[i] else 'regressed'
            errors.append(dict(test_index=int(i), group=name))
            selected.add(int(i))
    selected = {row['test_index'] for row in cams}
    for row in errors:
        if len(cams) >= 5:
            break
        if row['test_index'] not in selected:
            cams.append(row.copy())
            selected.add(row['test_index'])
    return groups, errors, cams


def main():
    manifest_path = ROOT/'outputs/e6/frozen_models.json'
    manifest_hash = digest(manifest_path)
    audit = read_json(ROOT/'outputs/e6/audit.json')
    if manifest_hash != audit['frozen_manifest_sha256']:
        raise ValueError('E6 freeze manifest changed')
    frozen = read_json(manifest_path)
    verify_frozen(frozen)
    if (OUT/'status.json').exists() and read_json(OUT/'status.json')['state'] == 'completed':
        saved = read_json(OUT/'audit.json')
        assert saved['frozen_manifest_sha256'] == manifest_hash
        for item in saved['output_files']:
            if digest(ROOT/item['path']) != item['sha256']:
                raise ValueError(f'E7 output changed: {item["path"]}')
        print('Completed E7 outputs and E6 freeze verified; no new evaluation.', flush=True)
        return
    OUT.mkdir(parents=True, exist_ok=True)
    protocol = frozen['e7_protocol']
    assert protocol['samples'] == 10000 and protocol['device'] == 'cpu'
    assert not protocol['random_augmentation'] and not protocol['test_time_augmentation']
    assert not protocol['retraining'] and not protocol['refit_on_train_plus_validation']
    assert not protocol['test_results_may_change_selection']
    save_json(OUT/'protocol.json', dict(frozen_manifest_sha256=manifest_hash, **protocol,
        model_selection='already frozen by E6; no changes after viewing test',
        case_selection='first indices in corrected, both_wrong, regressed, both_correct; up to 2 per group plus first remaining final errors; up to 5 CAM cases',
        cam_target='common true class for both models', cam_layer='stages.2 output after final stage pooling',
        cam_normalization='ReLU, bilinear upsample 4x4 to 32x32, independently min-max normalized per map'))
    save_json(OUT/'status.json', dict(state='evaluating', test_evaluated=False, frozen_manifest_sha256=manifest_hash))
    seed_everything(2026, protocol['num_threads'])
    models, results, summaries, matrices, datasets = {}, {}, {}, {}, {}
    records = {item['role']: item for item in frozen['models']}
    assert set(records) == {'baseline', 'final'}
    classes = frozen['classes']
    for role in ['baseline', 'final']:
        record = records[role]
        prep = record['preprocessing']
        assert prep['input_size'] == [3, 32, 32] and not prep['random_augmentation']
        assert prep['operations'] == ['ToTensor', 'Normalize']
        dataset = CIFAR10(ROOT/record['config']['data_dir'], train=False, download=False,
            transform=transforms.Compose([transforms.ToTensor(), transforms.Normalize(prep['mean'], prep['std'])]))
        assert dataset.classes == classes and len(dataset) == 10000
        assert np.array_equal(np.bincount(dataset.targets, minlength=10), np.full(10, 1000))
        loader = DataLoader(dataset, batch_size=protocol['batch_size'], shuffle=False, num_workers=protocol['num_workers'])
        model = create_model(record['config']).to(memory_format=torch.channels_last).eval()
        checkpoint = torch.load(ROOT/record['checkpoint'], map_location='cpu', weights_only=False)
        assert checkpoint['epoch'] == record['checkpoint_epoch']
        model.load_state_dict(checkpoint['model'], strict=True)
        before = {key: value.clone() for key, value in model.state_dict().items()}
        result = run_epoch(model, loader, torch.nn.CrossEntropyLoss(), torch.device('cpu'))
        assert all(torch.equal(value, model.state_dict()[key]) for key, value in before.items())
        summary, cm = export_test(result, classes, OUT/role, record)
        models[role], results[role], summaries[role], matrices[role], datasets[role] = model, result, summary, cm, dataset
        print(f'{role}: official test Accuracy={summary["accuracy"]:.2%}, Macro-F1={summary["macro_f1"]:.6f}, correct={summary["correct"]}/10000', flush=True)

    targets = np.array(results['baseline']['targets'])
    assert np.array_equal(targets, results['final']['targets'])
    predictions = {role: np.array(result['predictions']) for role, result in results.items()}
    groups, error_cases, cam_cases = choose_cases(targets, predictions['baseline'], predictions['final'])
    assert len(error_cases) == 10 and 3 <= len(cam_cases) <= 5
    paired_rows = []
    for i in range(10000):
        paired_rows.append(dict(test_index=i, true_class=int(targets[i]),
            baseline_prediction=int(predictions['baseline'][i]), final_prediction=int(predictions['final'][i]),
            baseline_confidence=results['baseline']['confidences'][i], final_confidence=results['final']['confidences'][i]))
    save_csv(OUT/'paired_predictions.csv', paired_rows)
    comparison = []
    for role, summary in summaries.items():
        comparison.append(dict(role=role, candidate=summary['candidate'], evaluation_split='test', samples=10000,
            correct=summary['correct'], accuracy=summary['accuracy'], macro_f1=summary['macro_f1'], loss=summary['loss'],
            validation_accuracy=records[role]['validation']['accuracy'],
            test_minus_validation_pp=100*(summary['accuracy']-records[role]['validation']['accuracy']),
            checkpoint_epoch=summary['checkpoint_epoch'], checkpoint_sha256=summary['checkpoint_sha256']))
    save_csv(OUT/'test_comparison.csv', comparison)
    class_rows = []
    for i, name in enumerate(classes):
        b, f = summaries['baseline']['per_class'][i], summaries['final']['per_class'][i]
        class_rows.append(dict(class_name=name, samples=1000, baseline_correct=b['correct'], final_correct=f['correct'],
            baseline_accuracy=b['accuracy'], final_accuracy=f['accuracy'], delta_pp=100*(f['accuracy']-b['accuracy'])))
    save_csv(OUT/'per_class_comparison.csv', class_rows)
    confusions = []
    for role, cm in matrices.items():
        off_diagonal = [(int(cm[i, j]), i, j) for i in range(10) for j in range(10) if i != j]
        for count, i, j in sorted(off_diagonal, key=lambda item: (-item[0], item[1], item[2]))[:10]:
            confusions.append(dict(role=role, true_class=classes[i], predicted_class=classes[j], count=count))
    save_csv(OUT/'top_confusions.csv', confusions)
    save_json(OUT/'paired_outcomes.json', dict(counts={key: len(value) for key, value in groups.items()},
        net_extra_correct=len(groups['corrected'])-len(groups['regressed']),
        sample_selection_rule='first ascending official test indices in each outcome group',
        illustrative_samples_not_random_representatives=True, error_cases=error_cases, gradcam_cases=cam_cases))

    fig, axes = plt.subplots(2, 5, figsize=(15, 10.5))
    for ax, case in zip(axes.flat, error_cases):
        i = case['test_index']
        ax.imshow(datasets['baseline'].data[i])
        ax.axis('off')
        ax.set_title(f'#{i} {case["group"]}\nTrue: {classes[targets[i]]}\n'
            f'Base: {classes[predictions["baseline"][i]]} ({results["baseline"]["confidences"][i]:.2f})\n'
            f'Final: {classes[predictions["final"][i]]} ({results["final"]["confidences"][i]:.2f})', fontsize=9)
    fig.suptitle('Official test: deterministic paired examples (includes failures and regressions)')
    fig.subplots_adjust(left=.02, right=.99, bottom=.03, top=.88, wspace=.12, hspace=.65)
    fig.savefig(OUT/'paired_error_cases.png', dpi=170)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(11, 4.5))
    x = np.arange(10)
    ax.bar(x-.2, [row['baseline_accuracy']*100 for row in class_rows], .4, label='Baseline C0')
    ax.bar(x+.2, [row['final_accuracy']*100 for row in class_rows], .4, label='Final C4')
    ax.set(xticks=x, xticklabels=classes, ylabel='Official test accuracy (%)', ylim=(0, 100))
    plt.setp(ax.get_xticklabels(), rotation=35, ha='right')
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT/'per_class_comparison.png', dpi=170)
    plt.close(fig)

    before_cam = {role: {key: value.clone() for key, value in model.state_dict().items()} for role, model in models.items()}
    cam_dir = OUT/'gradcam'
    cam_dir.mkdir(exist_ok=True)
    metadata, arrays = [], {}
    fig, axes = plt.subplots(len(cam_cases), 5, figsize=(13, len(cam_cases)*2.5), squeeze=False)
    for row, case in enumerate(cam_cases):
        i = case['test_index']
        original = datasets['baseline'].data[i].astype(np.float32)/255
        axes[row, 0].imshow(original)
        axes[row, 0].set_title(f'#{i} {case["group"]}\nTrue / CAM target: {classes[targets[i]]}', fontsize=9)
        for col, role in [(1, 'baseline'), (3, 'final')]:
            model = models[role]
            image = datasets[role][i][0].unsqueeze(0).contiguous(memory_format=torch.channels_last)
            cam, logits, native_size = grad_cam(model, model.stages[2], image, int(targets[i]))
            assert native_size == [4, 4] and int(logits.argmax()) == int(predictions[role][i])
            arrays[f'{role}_{i}'] = cam
            heat = plt.get_cmap('jet')(cam)[..., :3]
            overlay = np.clip(.55*original+.45*heat, 0, 1)
            axes[row, col].imshow(cam, cmap='jet', vmin=0, vmax=1)
            axes[row, col].set_title(f'{role} CAM (true class)', fontsize=9)
            axes[row, col+1].imshow(overlay)
            axes[row, col+1].set_title(f'Pred: {classes[predictions[role][i]]}\np={results[role]["confidences"][i]:.2f}', fontsize=9)
            metadata.append(dict(test_index=i, group=case['group'], role=role, target_class=int(targets[i]),
                target_class_name=classes[targets[i]], predicted_class=int(predictions[role][i]),
                layer='stages.2 output after pooling', native_size=native_size, output_size=[32, 32],
                normalization='independent min-max per map after ReLU and bilinear upsampling',
                cam_has_positive_response=bool(cam.max() > 0), weights_updated=False))
        for ax in axes[row]:
            ax.axis('off')
    fig.suptitle('Grad-CAM: common true-class target; native 4x4 maps, independently normalized', fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, .97))
    fig.savefig(cam_dir/'comparison.png', dpi=170)
    plt.close(fig)
    np.savez_compressed(cam_dir/'heatmaps.npz', **arrays)
    save_json(cam_dir/'metadata.json', metadata)
    for role, model in models.items():
        assert all(torch.equal(value, model.state_dict()[key]) for key, value in before_cam[role].items())
        assert all(parameter.grad is None for parameter in model.parameters())
        assert digest(ROOT/records[role]['checkpoint']) == records[role]['checkpoint_sha256']

    # 根据已保存的 CSV 独立重建指标和混淆矩阵。
    for role in ['baseline', 'final']:
        with (OUT/role/'predictions.csv').open(encoding='utf-8', newline='') as stream:
            saved = list(csv.DictReader(stream))
        assert [int(row['test_index']) for row in saved] == list(range(10000))
        rebuilt, cm = summarize_predictions([int(row['true_class']) for row in saved],
            [int(row['predicted_class']) for row in saved], classes)
        assert rebuilt['accuracy'] == summaries[role]['accuracy']
        assert rebuilt['macro_f1'] == summaries[role]['macro_f1']
        assert np.array_equal(cm, np.loadtxt(OUT/role/'confusion_matrix.csv', delimiter=',', skiprows=1))
    assert sum(map(len, groups.values())) == 10000
    assert len(groups['corrected'])-len(groups['regressed']) == summaries['final']['correct']-summaries['baseline']['correct']
    lines = ['# E7 最终测试与误差分析', '', '两套模型均来自 E6 预先冻结的权重和确定性预处理；测试后未改选模型或调参。', '',
        '| 模型 | 正确数 / 10,000 | 测试 Accuracy | Macro-F1 | 测试 Loss |',
        '| --- | --- | --- | --- | --- |']
    lines += [f'| {r["role"]} ({r["candidate"]}) | {r["correct"]} | {r["accuracy"]:.2%} | {r["macro_f1"]:.6f} | {r["loss"]:.6f} |' for r in comparison]
    lines += ['', f'最终模型比 Baseline 测试 Accuracy 提高 {(summaries["final"]["accuracy"]-summaries["baseline"]["accuracy"])*100:.2f} 个百分点。',
        f'纠正 Baseline 错误 {len(groups["corrected"])} 张，新增错误 {len(groups["regressed"])} 张，净增加正确 {len(groups["corrected"])-len(groups["regressed"])} 张。',
        f'两者均正确 {len(groups["both_correct"])} 张，两者均错误 {len(groups["both_wrong"])} 张。', '', '## 每类结果', '',
        '| 类别 | Baseline | 最终模型 | 变化（百分点） |', '| --- | --- | --- | --- |']
    lines += [f'| {r["class_name"]} | {r["baseline_accuracy"]:.2%} | {r["final_accuracy"]:.2%} | {r["delta_pp"]:+.2f} |' for r in class_rows]
    lines += ['', '## 主要混淆与示例', '']
    for role in ['baseline', 'final']:
        top = [row for row in confusions if row['role'] == role][:3]
        lines.append(role+': '+ '；'.join(f'{r["true_class"]} → {r["predicted_class"]}：{r["count"]} 张' for r in top)+'。')
    lines += ['', '样本按各预测结果组中官方测试索引升序选取，包含纠正、仍错、退步与正确参照；不是随机代表样本或最佳效果筛选。',
        '具体样本见 paired_error_cases.png，预测与置信度见 paired_predictions.csv；样本组数量见 paired_outcomes.json。',
        '', '## Grad-CAM 解释边界', '',
        '两模型使用同一图像的真实类别作为目标类别，解释该类 logit 的空间响应；对错分样本，这不等同于解释其实际错误预测类别。',
        '目标层为 stages.2 的池化后输出，原生空间分辨率只有 4×4，双线性插值到 32×32；每幅图独立归一化，颜色强度不能跨模型直接比较。',
        '热力图是定性线索，不证明因果、精确定位或 SE 学到了正确目标。遮挡、背景和类间相似性等错误原因只能作为结合原图的解释假设。',
        'Grad-CAM 未更新模型参数或 BatchNorm 状态，未累积参数梯度；权重快照哈希保持不变。',
        '', '## 局限与后续交付', '',
        '本次为单训练种子最终评价，不报告跨种子稳定性或显著性。测试结果只用于报告，不开展新一轮调参。',
        'E7 指标与图表完成后，仍需将原理、E0—E6 证据及本节测试分析整合成正式报告，整理代码和提交包。']
    (OUT/'analysis.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    verify_frozen(frozen)
    outputs = [dict(path=path.relative_to(ROOT).as_posix(), sha256=digest(path))
               for path in sorted(OUT.rglob('*')) if path.is_file() and path.name not in ['status.json', 'audit.json']]
    save_json(OUT/'audit.json', dict(state='passed', frozen_manifest_sha256=manifest_hash,
        evaluation_split='test', samples_per_model=10000, identical_target_order=True,
        metrics_rebuilt_from_predictions=True, class_totals_verified=True,
        paired_outcomes_verified=True, gradcam_examples=len(cam_cases),
        model_state_unchanged=True, no_parameter_gradients=True, frozen_weights_unchanged=True,
        new_training_epochs=0, output_files=outputs))
    save_json(OUT/'status.json', dict(state='completed', scope='E7 final test and explanations',
        test_evaluated=True, frozen_manifest_sha256=manifest_hash,
        new_training_epochs=0, next_task='formal report and submission packaging'))
    print('E7 completed: test metrics, paired error analysis and Grad-CAM; no retraining or selection changes.', flush=True)


if __name__ == '__main__':
    main()
