import unittest
import numpy as np
from data_loader import load_sample
from noise import add_noise


class TestNoise(unittest.TestCase):
    def test_noise_types_and_bounds(self):
        base = load_sample("geometric_shapes.png")
        for kind, level in [("none", 0), ("gaussian", 20), ("salt_pepper", 10), ("speckle", 20)]:
            noisy = add_noise(base, kind=kind, level=level)
            self.assertEqual(noisy.shape, base.shape)
            self.assertEqual(noisy.dtype, np.uint8)
            self.assertGreaterEqual(int(noisy.min()), 0)
            self.assertLessEqual(int(noisy.max()), 255)