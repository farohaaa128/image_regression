import unittest
import numpy as np
from data_loader import load_image, load_sample


class TestDataLoader(unittest.TestCase):
    def test_load_sample_shape_and_dtype(self):
        img = load_sample("checkerboard.png")
        self.assertIsInstance(img, np.ndarray)
        self.assertEqual(img.shape, (128, 128))
        self.assertEqual(img.dtype, np.uint8)

    def test_load_image_custom_size(self):
        img = load_image("data/test_images/geometric_shapes.png", size=(64, 64))
        self.assertEqual(img.shape, (64, 64))
        self.assertEqual(img.dtype, np.uint8)