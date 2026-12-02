"""对验证集输入进行 CPU 推理基准测试；不计算梯度或评估测试集。"""
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torchvision.datasets import CIFAR10

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from models.model_factory import create_model
from utils.engine import seed_everything

DIRECTORY = ROOT/'outputs/e2'


def main():
    selected = json.loads((DIRECTORY/'selection.json').read_text())['selected_scheme']
    paths = [ROOT/'outputs/e1/A2_screening'] + [DIRECTORY/f'S{i}_screening' for i in range(5)]
    paths += [ROOT/'outputs/e1/A2_full', DIRECTORY/'S0_full', DIRECTORY/f'{selected}_full']
    info = json.loads((ROOT/'data/dataset_info.json').read_text())
    with np.load(ROOT/'data/splits/cifar10_seed2026.npz') as split:
        indices = split['val'][:128].copy()
    base = CIFAR10(ROOT/'data', train=True, download=False)
    images = torch.from_numpy(base.data[indices].copy()).permute(0, 3, 1, 2).float()/255
    images = (images-torch.tensor(info['mean'])[None, :, None, None])/torch.tensor(info['std'])[None, :, None, None]
    images = images.contiguous(memory_format=torch.channels_last)
    records = []
    for path in paths:
        config = json.loads((path/'config.json').read_text())
        assert config['device'] == 'cpu' and config['num_threads'] == 8
        seed_everything(config['seed'], config['num_threads'])
        model = create_model(config).to(memory_format=torch.channels_last).eval()
        checkpoint = torch.load(path/'best_model.pth', map_location='cpu', weights_only=False)
        model.load_state_dict(checkpoint['model'])
        with torch.inference_mode():
            for _ in range(5):
                model(images)
            times = []
            for _ in range(25):
                started = time.perf_counter()
                model(images)
                times.append(time.perf_counter()-started)
        median = float(np.median(times))
        records.append(dict(run_path=str(path.resolve()), checkpoint_epoch=checkpoint['epoch'],
                            batch_size=128, warmup_batches=5, measured_batches=25,
                            median_batch_ms=median*1000, p95_batch_ms=float(np.percentile(times, 95))*1000,
                            median_amortized_ms_per_image=median*1000/128,
                            images_per_second=128/median,
                            parameters=sum(p.numel() for p in model.parameters())))
        print(f'Benchmarked {path.name}: median {median*1000:.2f} ms/batch', flush=True)
    report = dict(device='cpu', threads=8, platform=platform.platform(), torch=torch.__version__,
                  input_source='first 128 saved validation indices, ToTensor + training normalization',
                  input_sha256=hashlib.sha256(images.numpy().tobytes()).hexdigest(),
                  timing_scope='model forward only, batch 128; excludes data loading and preprocessing',
                  note='Amortized per-image time is not batch-size-1 latency; sequential host timings may vary.',
                  test_evaluated=False, records=records)
    (DIRECTORY/'inference_benchmark.json').write_text(json.dumps(report, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
