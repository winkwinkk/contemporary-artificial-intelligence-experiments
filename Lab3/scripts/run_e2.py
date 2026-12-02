"""E2：执行五种 SE 放置位置初筛，再完成 S0 和选定 SE 模型的验证。"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.experiment_runner import read_json, run_experiment

DIRECTORY = ROOT/'outputs/e2'


def main():
    DIRECTORY.mkdir(parents=True, exist_ok=True)
    protocol = dict(screening_epochs=10, full_epochs=50, seed=2026, augmentation='flip',
                    se_reduction=16, se_stages=[[], [1], [2], [3], [1, 2, 3]],
                    blocks_per_stage=1, channels=[64, 128, 256],
                    placement='after main branch BN2, before addition; ReLU and pool after addition',
                    initialization='main convolution and classifier initialization matched; isolated shortcut/SE seeds',
                    selection='best validation accuracy among S1-S4; tie: lower validation loss then ID',
                    baseline_screening='outputs/e1/A2_screening', baseline_full='outputs/e1/A2_full',
                    repeated_seeds=False, test_evaluated=False)
    path = DIRECTORY/'protocol.json'
    if path.exists() and read_json(path) != protocol:
        raise ValueError('E2 protocol changed')
    path.write_text(json.dumps(protocol, indent=2), encoding='utf-8')
    for i in range(5):
        run_experiment(f'S{i}', ROOT/f'configs/e2_S{i}.yaml', DIRECTORY/f'S{i}_screening',
                       10, DIRECTORY/'runner.log')
    subprocess.run([sys.executable, 'scripts/compare_e2.py', '--screening-only'], cwd=ROOT, check=True)
    candidates = []
    for i in range(1, 5):
        summary = read_json(DIRECTORY/f'S{i}_screening/summary.json')
        candidates.append((summary['accuracy'], -summary['loss'], -i, f'S{i}'))
    selected = max(candidates)[-1]
    selection = dict(selected_scheme=selected, rule=protocol['selection'], test_evaluated=False)
    selection_path = DIRECTORY/'selection.json'
    if selection_path.exists() and read_json(selection_path) != selection:
        raise ValueError('Saved selection no longer matches screening')
    selection_path.write_text(json.dumps(selection, indent=2), encoding='utf-8')
    for scheme in ['S0', selected]:
        full = DIRECTORY/f'{scheme}_full'
        if not full.exists():
            shutil.copytree(DIRECTORY/f'{scheme}_screening', full)
        run_experiment(scheme, ROOT/f'configs/e2_{scheme}.yaml', full, 50, DIRECTORY/'runner.log')
    subprocess.run([sys.executable, 'scripts/benchmark_e2.py'], cwd=ROOT, check=True)
    subprocess.run([sys.executable, 'scripts/compare_e2.py'], cwd=ROOT, check=True)
    (DIRECTORY/'status.json').write_text(json.dumps(dict(state='completed', **selection), indent=2), encoding='utf-8')
    print('E2 single-seed screening and key validation complete.', flush=True)


if __name__ == '__main__':
    main()
