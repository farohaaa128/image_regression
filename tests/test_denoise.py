import unittest
import numpy as np

from data_loader import load_sample
from denoise import denoise_image
from noise import add_noise


class TestDenoise(unittest.TestCase):
    def setUp(self):
        self.base = load_sample("geometric_shapes.png")

    def test_supported_methods_output_shape_dtype_and_range(self):
        noisy = add_noise(self.base, kind="salt_pepper", level=10)
        for method in ("none", "median", "gaussian", "mean", "bilateral"):
            with self.subTest(method=method):
                out = denoise_image(noisy, method=method, ksize=3)
                self.assertIsInstance(out, np.ndarray)
                self.assertEqual(out.shape, self.base.shape)
                self.assertEqual(out.dtype, np.uint8)
                self.assertGreaterEqual(int(out.min()), 0)
                self.assertLessEqual(int(out.max()), 255)

    def test_even_kernel_size_is_normalized(self):
        out = denoise_image(self.base, method="median", ksize=4)
        self.assertEqual(out.shape, self.base.shape)
        self.assertEqual(out.dtype, np.uint8)

    def test_invalid_inputs_raise_value_error(self):
        with self.assertRaises(ValueError):
            denoise_image(None, method="median")

        img_3d = np.zeros((128, 128, 3), dtype=np.uint8)
        with self.assertRaises(ValueError):
            denoise_image(img_3d, method="median")

        with self.assertRaises(ValueError):
            denoise_image(self.base, method="unknown_filter")

        with self.assertRaises(ValueError):
            denoise_image(self.base, method="median", ksize=0)


if __name__ == "__main__":
    unittest.main()