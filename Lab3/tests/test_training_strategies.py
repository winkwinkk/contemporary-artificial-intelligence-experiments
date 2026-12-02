"""检查调度终点、恢复逻辑以及因果前缀早停回放。"""
import math
import unittest

import torch

from utils.training_strategies import create_scheduler, replay_early_stopping


class StrategyTests(unittest.TestCase):
    def setup_optimizer(self):
        parameter = torch.nn.Parameter(torch.ones(1))
        optimizer = torch.optim.SGD([parameter], lr=0.1, momentum=0.9)
        scheduler = create_scheduler(optimizer, dict(scheduler='cosine', learning_rate=0.1,
                                                    cosine_t_max=50, cosine_eta_min=0.001))
        return optimizer, scheduler

    def test_cosine_used_lr_and_endpoint(self):
        optimizer, scheduler = self.setup_optimizer()
        used = []
        for epoch in range(50):
            used.append(optimizer.param_groups[0]['lr'])
            optimizer.step()
            scheduler.step()
            expected = 0.001+0.099*(1+math.cos(math.pi*epoch/50))/2
            self.assertAlmostEqual(used[-1], expected, places=12)
        self.assertEqual(used[0], 0.1)
        self.assertTrue(all(a > b for a, b in zip(used, used[1:])))
        self.assertAlmostEqual(optimizer.param_groups[0]['lr'], 0.001, places=12)

    def test_scheduler_resume_continues_original_cycle(self):
        optimizer, scheduler = self.setup_optimizer()
        for _ in range(17):
            optimizer.step()
            scheduler.step()
        optimizer_state, scheduler_state = optimizer.state_dict(), scheduler.state_dict()
        restored_optimizer, restored_scheduler = self.setup_optimizer()
        restored_optimizer.load_state_dict(optimizer_state)
        restored_scheduler.load_state_dict(scheduler_state)
        for _ in range(17, 50):
            self.assertEqual(optimizer.param_groups[0]['lr'], restored_optimizer.param_groups[0]['lr'])
            optimizer.step()
            scheduler.step()
            restored_optimizer.step()
            restored_scheduler.step()
        self.assertEqual(scheduler.state_dict(), restored_scheduler.state_dict())

    def history(self, losses, accuracies=None):
        accuracies = accuracies or [0.5]*len(losses)
        return [dict(epoch=i+1, val_loss=loss, val_accuracy=accuracy, epoch_time=10)
                for i, (loss, accuracy) in enumerate(zip(losses, accuracies))]

    def test_replay_excludes_future_best_and_marks_estimates(self):
        history = self.history([1.0, 0.9, 0.9, 1.0, 0.5], [0.4, 0.5, 0.6, 0.55, 0.9])
        result = replay_early_stopping(history, patience=2)
        self.assertTrue(result['triggered'])
        self.assertEqual(result['simulated_stop_epoch'], 4)
        self.assertEqual(result['monitored_best_loss_epoch'], 2)
        self.assertEqual(result['prefix_best_accuracy_epoch'], 3)
        self.assertEqual(result['prefix_best_val_accuracy'], 0.6)
        self.assertEqual(result['simulated_saved_epochs'], 1)
        self.assertEqual(result['estimated_avoided_elapsed_seconds'], 10)
        self.assertAlmostEqual(result['accuracy_loss_vs_full_pp'], 30)
        self.assertFalse(result['actual_training_saved'])
        self.assertFalse(result['checkpoint_exported'])

    def test_replay_patience_reset_and_no_stop(self):
        result = replay_early_stopping(self.history([1.0, 1.0, 0.9, 0.9, 0.8]), patience=2)
        self.assertFalse(result['triggered'])
        self.assertEqual(result['simulated_stop_epoch'], 5)
        self.assertEqual(result['estimated_avoided_elapsed_seconds'], 0)
        self.assertEqual(result['monitored_best_loss_epoch'], 5)

    def test_replay_flat_loss_and_invalid_values(self):
        result = replay_early_stopping(self.history([1.0]*10), patience=8)
        self.assertEqual(result['simulated_stop_epoch'], 9)
        with self.assertRaises(ValueError):
            replay_early_stopping(self.history([float('nan')]))


if __name__ == '__main__':
    unittest.main()
