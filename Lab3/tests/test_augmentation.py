"""确保 E1 只增强训练数据，并保持断点恢复协议。"""
import unittest

import numpy as np
from PIL import Image
import torch
from torchvision import transforms

from utils.augmentations import Cutout, MODES, build_transform


class AugmentationTests(unittest.TestCase):
    def setUp(self):
        self.image = Image.fromarray(np.arange(32*32*3, dtype=np.uint8).reshape(32, 32, 3))
        self.mean, self.std = [0.4, 0.5, 0.6], [0.2, 0.3, 0.4]

    def test_validation_is_identical_for_all_modes_and_consumes_no_randomness(self):
        expected = transforms.Normalize(self.mean, self.std)(transforms.ToTensor()(self.image))
        for mode in MODES:
            torch.manual_seed(2026)
            before = torch.get_rng_state().clone()
            result = build_transform(self.mean, self.std, mode, training=False)(self.image)
            self.assertTrue(torch.equal(result, expected), mode)
            self.assertTrue(torch.equal(before, torch.get_rng_state()), mode)

    def test_training_is_reproducible_and_preserves_shape(self):
        for mode in MODES:
            transform = build_transform(self.mean, self.std, mode, training=True)
            torch.manual_seed(2026)
            first = transform(self.image)
            torch.manual_seed(2026)
            second = transform(self.image)
            self.assertTrue(torch.equal(first, second), mode)
            self.assertEqual(tuple(first.shape), (3, 32, 32))
            self.assertTrue(torch.isfinite(first).all())

    def test_cutout_has_one_bounded_square_without_mutating_input(self):
        original = torch.ones(3, 32, 32)
        torch.manual_seed(2026)
        result = Cutout(16)(original)
        self.assertTrue(torch.equal(original, torch.ones_like(original)))
        mask = result[0] == 0
        ys, xs = torch.where(mask)
        self.assertGreater(len(ys), 0)
        self.assertLessEqual(len(ys), 16*16)
        self.assertLessEqual(int(ys.max()-ys.min()+1), 16)
        self.assertLessEqual(int(xs.max()-xs.min()+1), 16)
        self.assertEqual(len(ys), int((ys.max()-ys.min()+1)*(xs.max()-xs.min()+1)))
        self.assertTrue(torch.equal(result[0], result[1]))
        self.assertTrue(torch.equal(result[1], result[2]))


if __name__ == '__main__':
    unittest.main()
