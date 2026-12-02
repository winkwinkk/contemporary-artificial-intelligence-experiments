"""检查网络结构、按样本加权指标和验证集隔离。"""
import unittest
import csv
import tempfile
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from models import BaselineCNN
from utils.engine import run_epoch, seed_everything
from utils.records import record_experiment


class E0Tests(unittest.TestCase):
    def setUp(self):
        seed_everything(2026, 2)

    def test_architecture_shapes_and_parameter_count(self):
        model = BaselineCNN().eval()
        images = torch.randn(2, 3, 32, 32)
        with torch.no_grad():
            features = images
            for stage, shape in zip(model.stages, [(2, 64, 16, 16), (2, 128, 8, 8), (2, 256, 4, 4)]):
                features = stage(features)
                self.assertEqual(tuple(features.shape), shape)
            self.assertEqual(tuple(model(images).shape), (2, 10))
        self.assertEqual(sum(p.numel() for p in model.parameters()), 1148874)

    def test_validation_is_sample_weighted_and_does_not_update_batchnorm(self):
        model = nn.Sequential(nn.BatchNorm2d(3), nn.Flatten(), nn.Linear(12, 10)).eval()
        images, labels = torch.randn(5, 3, 2, 2), torch.tensor([0, 1, 2, 3, 4])
        before = {key: value.clone() for key, value in model.state_dict().items()}
        with torch.no_grad():
            logits = model(images)
            expected_loss = nn.CrossEntropyLoss()(logits, labels).item()
            expected_predictions = logits.argmax(1).tolist()
        # 最后一批样本数不同时，可避免意外平均各批次均值。
        result = run_epoch(model, DataLoader(TensorDataset(images, labels), batch_size=3),
                           nn.CrossEntropyLoss(), torch.device('cpu'))
        self.assertAlmostEqual(result['loss'], expected_loss, places=6)
        self.assertEqual(result['predictions'], expected_predictions)
        for key, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, before[key]), key)
        self.assertTrue(all(parameter.grad is None for parameter in model.parameters()))

    def test_nonfinite_loss_is_rejected(self):
        model = nn.Sequential(nn.Flatten(), nn.Linear(12, 10))
        images = torch.full((2, 3, 2, 2), float('nan'))
        loader = DataLoader(TensorDataset(images, torch.tensor([0, 1])), batch_size=2)
        with self.assertRaises(FloatingPointError):
            run_epoch(model, loader, nn.CrossEntropyLoss(), torch.device('cpu'))

    def test_experiment_record_updates_without_test_scores(self):
        config = dict(experiment='E0', seed=2026, augmentation='none', learning_rate=0.1,
                      momentum=0.9, weight_decay=0.0005, batch_size=128, loss='cross_entropy')
        summary = dict(run_kind='screening', completed_epochs=3, checkpoint_epoch=2,
                       accuracy=0.5, macro_f1=0.49, parameters=10, total_epoch_seconds=20)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            directory = root / 'outputs' / 'example'
            directory.mkdir(parents=True)
            with patch('utils.records.ROOT', root):
                record_experiment(directory, config, summary)
                record_experiment(directory, config, dict(summary, accuracy=0.6))
                record_experiment(directory, config, dict(summary, run_kind='smoke'))
            with (root / 'outputs/experiment_summary.csv').open(encoding='utf-8', newline='') as f:
                records = list(csv.DictReader(f))
            self.assertEqual(len(records), 1)
            self.assertEqual(float(records[0]['best_val_acc']), 0.6)
            self.assertEqual(records[0]['test_acc'], '')


if __name__ == '__main__':
    unittest.main()
