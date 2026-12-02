"""运行一次已配置的实验，跳过已完成的轮次预算并安全恢复。"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def run_experiment(label, config, directory, epochs, log_path):
    status_path = directory / 'status.json'
    if status_path.exists():
        status = read_json(status_path)
        if status['state'] == 'completed' and status['completed_epochs'] == epochs:
            print(f'重用已完成的 {directory.name}', flush=True)
            return
    command = [sys.executable, '-u', str(ROOT/'main.py'), '--config', str(config),
               '--output', str(directory), '--epochs', str(epochs)]
    if (directory/'last_model.pth').exists():
        command.append('--resume')
    with log_path.open('a', encoding='utf-8') as log:
        log.write('\nCOMMAND: '+repr(command)+'\n')
        log.flush()
        process = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace')
        try:
            for line in process.stdout:
                log.write(line)
                log.flush()
                print(f'[{label}] {line}', end='', flush=True)
            if process.wait() != 0:
                raise RuntimeError(f'实验失败: {directory}; 请查看 {log_path}')
        except BaseException:
            process.terminate()
            process.wait()
            raise
