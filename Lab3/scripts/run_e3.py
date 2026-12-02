"""仅运行 E3 核心实验：Cosine 调度 50 轮、三组权重衰减初筛及回溯日志回放。"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.experiment_runner import read_json, run_experiment

DIRECTORY = ROOT/'outputs/e3'


def main():
    DIRECTORY.mkdir(parents=True, exist_ok=True)
    protocol = dict(model='S4 Residual+SE', seed=2026, augmentation='flip',
                    new_epoch_budget=80, cosine_epochs=50, cosine_t_max=50, cosine_eta_min=0.001,
                    cosine_initial_lr=0.1, cosine_weight_decay=0.0005,
                    lr_step_timing='after epoch; log actual used LR; checkpoint next-epoch optimizer and scheduler state',
                    wd_new_candidates=[0, 0.0001, 0.001], wd_epochs=10, wd_scheduler='none',
                    reference_full='outputs/e2/S4_full', reference_screening='outputs/e2/S4_screening',
                    initialization='same random initialization, not pretrained/fine-tuned checkpoints',
                    replay=dict(monitor='val_loss', patience=8, min_delta=0, starts_at_epoch=1,
                                classification_selection='max prefix val accuracy; tie lower val loss',
                                record_type='log_replay_simulation'),
                    conditional_extensions_run=False, test_evaluated=False)
    path = DIRECTORY/'protocol.json'
    if path.exists() and read_json(path) != protocol:
        raise ValueError('Saved E3 protocol differs')
    path.write_text(json.dumps(protocol, indent=2), encoding='utf-8')
    run_experiment('T1', ROOT/'configs/e3_cosine.yaml', DIRECTORY/'T1_cosine', 50, DIRECTORY/'runner.log')
    subprocess.run([sys.executable, 'scripts/compare_e3.py', '--scheduler-only'], cwd=ROOT, check=True)
    for label in ['R0', 'R1', 'R3']:
        run_experiment(label, ROOT/f'configs/e3_{label}.yaml', DIRECTORY/f'{label}_screening', 10, DIRECTORY/'runner.log')
    subprocess.run([sys.executable, 'scripts/compare_e3.py'], cwd=ROOT, check=True)
    (DIRECTORY/'status.json').write_text(json.dumps(dict(state='completed', scope='E3 core',
        new_epochs=80, early_stopping='log_replay_simulation',
        conditional_extensions_run=False, test_evaluated=False), indent=2), encoding='utf-8')
    print('E3 core completed: 80 new epochs and two retrospective simulations; no test evaluation.', flush=True)


if __name__ == '__main__':
    main()
