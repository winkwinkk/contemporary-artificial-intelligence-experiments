"""顺序、可恢复地执行 E1：先进行 10 轮初筛，再验证一个关键候选共 50 轮。"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / 'outputs/e1'


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def run(scheme, directory, epochs):
    status_path = directory / 'status.json'
    if status_path.exists():
        status = read_json(status_path)
        if status['state'] == 'completed' and status['completed_epochs'] == epochs:
            print(f'重用已完成的 {directory.name}', flush=True)
            return
    command = [sys.executable, '-u', str(ROOT / 'main.py'), '--config', f'configs/e1_{scheme}.yaml',
               '--output', str(directory), '--epochs', str(epochs)]
    if (directory / 'last_model.pth').exists():
        command.append('--resume')
    with (DIRECTORY / 'runner.log').open('a', encoding='utf-8') as log:
        log.write('\nCOMMAND: ' + repr(command) + '\n')
        log.flush()
        process = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace')
        try:
            for line in process.stdout:
                log.write(line)
                log.flush()
                print(f'[{scheme}] {line}', end='', flush=True)
            if process.wait() != 0:
                raise RuntimeError(f'实验失败: {directory.name}; 请查看 runner.log')
        except BaseException:
            process.terminate()
            process.wait()
            raise


def main():
    DIRECTORY.mkdir(parents=True, exist_ok=True)
    protocol = dict(screening_epochs=10, full_epochs=50, seed=2026,
                    schemes=['A0', 'A1', 'A2', 'A3', 'A4'], cutout_length=16,
                    cutout_probability=1.0, cutout_fill='zero after normalization (training RGB mean)',
                    selection='best validation accuracy among A1-A4; tie: lower loss then scheme ID',
                    full_baseline_source='outputs/e0_screening (50 epochs)',
                    repeated_seeds=False, test_evaluated=False)
    protocol_path = DIRECTORY / 'protocol.json'
    if protocol_path.exists() and read_json(protocol_path) != protocol:
        raise ValueError('E1 protocol changed; use an independent experiment directory')
    protocol_path.write_text(json.dumps(protocol, indent=2), encoding='utf-8')
    for i in range(5):
        run(f'A{i}', DIRECTORY / f'A{i}_screening', 10)
    subprocess.run([sys.executable, 'scripts/compare_e1.py'], cwd=ROOT, check=True)
    candidates = []
    for i in range(1, 5):
        summary = read_json(DIRECTORY / f'A{i}_screening/summary.json')
        candidates.append((summary['accuracy'], -summary['loss'], -i, f'A{i}'))
    selected = max(candidates)[-1]
    selection = dict(selected_scheme=selected, rule=protocol['selection'],
                     screening_epochs=10, full_epochs=50, test_evaluated=False)
    selection_path = DIRECTORY / 'selection.json'
    if selection_path.exists() and read_json(selection_path) != selection:
        raise ValueError('Saved selection differs from current screening results')
    selection_path.write_text(json.dumps(selection, indent=2), encoding='utf-8')
    full = DIRECTORY / f'{selected}_full'
    if not full.exists():
        shutil.copytree(DIRECTORY / f'{selected}_screening', full)
    run(selected, full, 50)
    subprocess.run([sys.executable, 'scripts/compare_e1.py'], cwd=ROOT, check=True)
    (DIRECTORY / 'status.json').write_text(json.dumps(dict(state='completed', **selection), indent=2), encoding='utf-8')
    print('E1 初筛和单一种子关键验证完成。测试集未被触及。', flush=True)


if __name__ == '__main__':
    main()
