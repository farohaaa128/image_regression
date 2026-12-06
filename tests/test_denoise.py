import unittest
import numpy as np

from data_loader import load_sample
from denoise import denoise
from noise import add_noise


def _mse(a, b):
    return float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))


class TestDenoise(unittest.TestCase):
    def setUp(self):
        self.base = load_sample("geometric_shapes.png")

    def test_all_methods_output_shape_dtype_and_range(self):
        noisy = add_noise(self.base, kind="salt_pepper", level=10)
        for method in ("none", "gaussian", "median", "bilateral"):
            with self.subTest(method=method):
                out = denoise(noisy, method=method, ksize=3)
                self.assertEqual(out.shape, self.base.shape)
                self.assertEqual(out.dtype, np.uint8)
                self.assertGreaterEqual(int(out.min()), 0)
                self.assertLessEqual(int(out.max()), 255)

    def test_none_returns_unchanged_copy(self):
        out = denoise(self.base, method="none")
        np.testing.assert_array_equal(out, self.base)
        self.assertIsNot(out, self.base)

    def test_even_kernel_size_is_normalized(self):
        out = denoise(self.base, method="median", ksize=4)
        np.testing.assert_array_equal(out, denoise(self.base, method="median", ksize=5))

    def test_median_reduces_salt_pepper_error(self):
        np.random.seed(0)
        noisy = add_noise(self.base, kind="salt_pepper", level=10)
        out = denoise(noisy, method="median", ksize=3)
        self.assertLess(_mse(out, self.base), _mse(noisy, self.base))

    def test_filters_reduce_gaussian_noise_error(self):
        np.random.seed(0)
        noisy = add_noise(self.base, kind="gaussian", level=20)
        for method in ("gaussian", "median", "bilateral"):
            with self.subTest(method=method):
                out = denoise(noisy, method=method, ksize=3)
                self.assertLess(_mse(out, self.base), _mse(noisy, self.base))

    def test_invalid_inputs_raise_value_error(self):
        with self.assertRaises(ValueError):
            denoise(None, method="median")

        img_3d = np.zeros((128, 128, 3), dtype=np.uint8)
        with self.assertRaises(ValueError):
            denoise(img_3d, method="median")

        with self.assertRaises(ValueError):
            denoise(self.base, method="unknown_filter")

        with self.assertRaises(ValueError):
            denoise(self.base, method="median", ksize=0)


if __name__ == "__main__":
    unittest.main()
