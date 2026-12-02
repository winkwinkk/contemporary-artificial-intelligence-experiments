"""测试指标分母、平衡案例选择以及不会修改状态的 Grad-CAM。"""
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from run_e7 import choose_cases
from models.cnn import BaselineCNN
from models.residual_cnn import ResidualCNN
from utils.gradcam import grad_cam
from utils.test_evaluation import summarize_predictions


class FinalEvaluationTests(unittest.TestCase):
    def test_metrics_use_true_class_denominators(self):
        result, cm = summarize_predictions([0, 0, 0, 1], [0, 1, 1, 1], ['a', 'b'])
        self.assertEqual(result['accuracy'], .5)
        self.assertAlmostEqual(result['macro_f1'], .5)
        self.assertEqual(result['per_class'][0]['accuracy'], 1/3)
        self.assertEqual(result['per_class'][1]['accuracy'], 1)
        np.testing.assert_array_equal(cm, [[1, 2], [0, 1]])

    def test_invalid_labels_cannot_disappear_from_confusion_matrix(self):
        with self.assertRaises(ValueError):
            summarize_predictions([0, 2], [0, 1], ['a', 'b'])

    def test_case_selection_includes_regressions_and_follows_index_order(self):
        target = np.zeros(12, dtype=int)
        baseline = np.array([1, 1, 0, 0]*3)
        final = np.array([0, 1, 1, 0]*3)
        groups, errors, cams = choose_cases(target, baseline, final)
        self.assertEqual({key: len(value) for key, value in groups.items()},
                         dict(corrected=3, both_wrong=3, regressed=3, both_correct=3))
        self.assertEqual([row['test_index'] for row in cams[:4]], [0, 1, 2, 3])
        self.assertEqual(len(errors), 10)
        self.assertEqual(len({row['test_index'] for row in errors}), 10)
        self.assertEqual(len(cams), 5)

    def test_gradcam_supports_inplace_networks_without_changing_state(self):
        torch.set_num_threads(2)
        for model in [BaselineCNN((8, 16, 32)), ResidualCNN((8, 16, 32), se_stages=[1, 2, 3])]:
            model.eval()
            before = {key: value.clone() for key, value in model.state_dict().items()}
            image = torch.randn(1, 3, 32, 32)
            hooks_before = len(model.stages[2]._forward_hooks)
            with torch.no_grad():
                cam, logits, size = grad_cam(model, model.stages[2], image, 3)
            self.assertEqual(size, [4, 4])
            self.assertEqual(cam.shape, (32, 32))
            self.assertTrue(np.isfinite(cam).all())
            self.assertGreaterEqual(cam.min(), 0)
            self.assertLessEqual(cam.max(), 1)
            self.assertEqual(logits.shape, (1, 10))
            self.assertTrue(all(torch.equal(before[key], value) for key, value in model.state_dict().items()))
            self.assertTrue(all(parameter.grad is None for parameter in model.parameters()))
            self.assertEqual(len(model.stages[2]._forward_hooks), hooks_before)

    def test_zero_response_is_finite_and_training_mode_is_rejected(self):
        model = BaselineCNN((8, 16, 32)).eval()
        with torch.no_grad():
            model.classifier[-1].weight.zero_()
        image = torch.ones(1, 3, 32, 32)
        cam, _, _ = grad_cam(model, model.stages[2], image, 0)
        self.assertTrue(np.array_equal(cam, np.zeros((32, 32))))
        model.train()
        with self.assertRaisesRegex(ValueError, 'eval mode'):
            grad_cam(model, model.stages[2], image, 0)


if __name__ == '__main__':
    unittest.main()
