"""检查 E2 网络结构、初始化控制、模块位置和梯度。"""
import unittest

import torch
from torch import nn

from models.cnn import BaselineCNN
from models.residual_cnn import ResidualCNN
from models.se_block import SEBlock


class ResidualTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(2026)

    def test_shared_initialization_and_rng_are_unchanged_by_se(self):
        plain = BaselineCNN()
        plain_rng = torch.get_rng_state().clone()
        for stages in [[], [1], [2], [3], [1, 2, 3]]:
            torch.manual_seed(2026)
            model = ResidualCNN(se_stages=stages)
            self.assertTrue(torch.equal(plain_rng, torch.get_rng_state()))
            for stage, block in zip(plain.stages, model.stages):
                self.assertTrue(torch.equal(stage[0].weight, block.conv1.weight))
                self.assertTrue(torch.equal(stage[3].weight, block.conv2.weight))
            self.assertTrue(torch.equal(plain.classifier[-1].weight, model.classifier[-1].weight))

    def test_placement_shapes_and_parameter_counts(self):
        expected = [1190922, 1191502, 1193106, 1199386, 1202150]
        for stages, count in zip([[], [1], [2], [3], [1, 2, 3]], expected):
            model = ResidualCNN(se_stages=stages).eval()
            self.assertEqual(sum(p.numel() for p in model.parameters()), count)
            self.assertEqual([i+1 for i, block in enumerate(model.stages) if isinstance(block.se, SEBlock)], stages)
            with torch.no_grad():
                features = torch.randn(2, 3, 32, 32)
                for block, shape in zip(model.stages, [(2, 64, 16, 16), (2, 128, 8, 8), (2, 256, 4, 4)]):
                    features = block(features)
                    self.assertEqual(tuple(features.shape), shape)
                self.assertEqual(tuple(model.classifier(features).shape), (2, 10))

    def test_se_precedes_residual_addition_and_all_parameters_receive_gradients(self):
        model = ResidualCNN(se_stages=[1, 2, 3])
        block = model.stages[0]
        captured = {}
        def capture(name):
            def hook(module, args, output):
                captured[name] = output.detach().clone()
            return hook
        hooks = [block.bn2.register_forward_hook(capture('bn2')),
                 block.shortcut.register_forward_hook(capture('shortcut')),
                 block.se.register_forward_hook(capture('se'))]
        images = torch.randn(2, 3, 32, 32)
        result = block(images)
        expected = nn.functional.max_pool2d(torch.relu(captured['se']+captured['shortcut']), 2)
        self.assertTrue(torch.equal(result.detach(), expected))
        for hook in hooks:
            hook.remove()
        nn.CrossEntropyLoss()(model(images), torch.tensor([1, 2])).backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_invalid_placement_is_rejected(self):
        for stages in [[0], [4], [1, 1]]:
            with self.assertRaises(ValueError):
                ResidualCNN(se_stages=stages)


if __name__ == '__main__':
    unittest.main()
