import numpy as np
import pytest

from metrics import evaluate, error_map, mse, psnr, rmse


@pytest.fixture
def images():
    """Two uint8 images whose pixels differ by exactly 10 everywhere."""
    original = np.array([
        [100, 150],
        [200, 250]
    ], dtype=np.uint8)

    predicted = np.array([
        [110, 140],
        [190, 240]
    ], dtype=np.uint8)

    return original, predicted


def test_mse_known_difference(images):
    original, predicted = images
    assert mse(original, predicted) == pytest.approx(100.0)


def test_mse_does_not_overflow_on_uint8():
    zeros = np.zeros((2, 2), dtype=np.uint8)
    full = np.full((2, 2), 255, dtype=np.uint8)
    assert mse(zeros, full) == pytest.approx(65025.0)


def test_rmse_is_square_root_of_mse(images):
    original, predicted = images
    assert rmse(original, predicted) == pytest.approx(10.0)
    assert rmse(original, predicted) == pytest.approx(np.sqrt(mse(original, predicted)))


def test_psnr_known_value(images):
    original, predicted = images
    # 10 * log10(255 ** 2 / 100)
    assert psnr(original, predicted) == pytest.approx(28.1308, abs=1e-3)


def test_psnr_is_infinite_for_identical_images(images):
    original, _ = images
    assert psnr(original, original) == float("inf")


def test_psnr_rejects_values_above_255(images):
    original, _ = images
    too_bright = original.astype(np.float64) * 2
    with pytest.raises(ValueError):
        psnr(original, too_bright)


def test_psnr_rejects_negative_values(images):
    original, _ = images
    too_dark = original.astype(np.float64) - 200
    with pytest.raises(ValueError):
        psnr(too_dark, original)


def test_error_map_values_and_dtype(images):
    original, predicted = images
    result = error_map(original, predicted)

    assert result.dtype == np.uint8
    assert result.shape == original.shape
    np.testing.assert_array_equal(result, np.full((2, 2), 10, dtype=np.uint8))


def test_error_map_clips_large_differences():
    a = np.zeros((2, 2), dtype=np.float64)
    b = np.full((2, 2), 300.0)
    np.testing.assert_array_equal(error_map(a, b), np.full((2, 2), 255, dtype=np.uint8))


def test_empty_images_raise():
    empty = np.array([], dtype=np.uint8)
    with pytest.raises(ValueError):
        mse(empty, empty)
    with pytest.raises(ValueError):
        evaluate(empty, empty)


def test_shape_mismatch_raises(images):
    original, _ = images
    with pytest.raises(ValueError):
        mse(original, np.zeros((3, 3), dtype=np.uint8))


def test_non_grayscale_raises():
    rgb = np.zeros((2, 2, 3), dtype=np.uint8)
    with pytest.raises(ValueError):
        mse(rgb, rgb)


def test_evaluate_returns_all_metrics(images):
    original, predicted = images
    result = evaluate(original, predicted)

    assert set(result) == {"mse", "rmse", "psnr"}
    assert result["mse"] == pytest.approx(100.0)
    assert result["rmse"] == pytest.approx(10.0)
    assert result["psnr"] == pytest.approx(28.1308, abs=1e-3)
    assert all(isinstance(value, float) for value in result.values())
