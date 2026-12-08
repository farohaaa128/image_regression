
import numpy as np
import pytest

from equalize import (
    global_equalization,
    clahe_equalization,
    equalize
)


def test_global_equalization_grayscale():
    img = np.random.randint(0, 256, (100, 100), dtype=np.uint8)

    result = global_equalization(img)

    assert result.shape == img.shape
    assert result.dtype == np.uint8


def test_global_equalization_color():
    img = np.random.randint(0, 256, (100, 100, 3), dtype=np.uint8)

    result = global_equalization(img)

    assert result.shape == img.shape
    assert result.dtype == np.uint8


def test_clahe_equalization_grayscale():
    img = np.random.randint(0, 256, (100, 100), dtype=np.uint8)

    result = clahe_equalization(img)

    assert result.shape == img.shape
    assert result.dtype == np.uint8


def test_clahe_equalization_color():
    img = np.random.randint(0, 256, (100, 100, 3), dtype=np.uint8)

    result = clahe_equalization(img)

    assert result.shape == img.shape
    assert result.dtype == np.uint8


def test_equalize_global_method():
    img = np.random.randint(0, 256, (50, 50), dtype=np.uint8)

    result = equalize(img, method="global")

    assert result.shape == img.shape


def test_equalize_clahe_method():
    img = np.random.randint(0, 256, (50, 50), dtype=np.uint8)

    result = equalize(img, method="clahe")

    assert result.shape == img.shape


def test_equalize_invalid_method():
    img = np.zeros((50, 50), dtype=np.uint8)

    with pytest.raises(ValueError):
        equalize(img, method="invalid")


def test_equalize_invalid_dtype():
    img = np.zeros((50, 50), dtype=np.float32)

    with pytest.raises(TypeError):
        global_equalization(img)


def test_equalize_invalid_dimensions():
    img = np.zeros((50, 50, 4), dtype=np.uint8)

    with pytest.raises(ValueError):
        global_equalization(img)


def test_equalize_empty_image():
    img = np.zeros((0, 50), dtype=np.uint8)

    with pytest.raises(ValueError):
        global_equalization(img)


def test_clahe_invalid_clip_limit():
    img = np.zeros((50, 50), dtype=np.uint8)

    with pytest.raises(ValueError):
        clahe_equalization(img, clip_limit=-1)


def test_clahe_invalid_tile_grid_size():
    img = np.zeros((50, 50), dtype=np.uint8)

    with pytest.raises(ValueError):
        clahe_equalization(img, tile_grid_size=(0, 8))
