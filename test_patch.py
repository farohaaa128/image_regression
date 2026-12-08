import numpy as np
import pytest

from features_patch import build_patch_features


@pytest.fixture
def image():
    """10 x 10 uint8 image where every pixel has a distinct value."""
    return np.arange(100, dtype=np.uint8).reshape(10, 10)


@pytest.mark.parametrize("patch", [3, 5, 7])
def test_output_shapes(image, patch):
    X, y = build_patch_features(image, patch=patch)

    assert X.shape == (image.shape[0] * image.shape[1], patch * patch - 1)
    assert y.shape == (image.shape[0] * image.shape[1],)


@pytest.mark.parametrize("patch", [3, 5, 7])
def test_values_are_normalized(image, patch):
    X, y = build_patch_features(image, patch=patch)

    assert X.min() >= 0.0
    assert X.max() <= 1.0
    assert y.min() >= 0.0
    assert y.max() <= 1.0


def test_targets_are_flattened_image(image):
    _, y = build_patch_features(image, patch=3)
    np.testing.assert_allclose(y, image.reshape(-1).astype(np.float64) / 255.0)


def test_center_pixel_is_excluded_from_features(image):
    X, y = build_patch_features(image, patch=3)
    normalized = image.astype(np.float64) / 255.0

    row = 4 * image.shape[1] + 4  # interior pixel (4, 4)
    expected = np.delete(normalized[3:6, 3:6].reshape(-1), 4)

    np.testing.assert_allclose(X[row], expected)
    assert y[row] == pytest.approx(normalized[4, 4])
    assert not np.any(np.isclose(X[row], normalized[4, 4]))


def test_border_uses_reflect_padding(image):
    X, _ = build_patch_features(image, patch=3)
    normalized = image.astype(np.float64) / 255.0
    padded = np.pad(normalized, 1, mode="reflect")

    expected = np.delete(padded[0:3, 0:3].reshape(-1), 4)  # pixel (0, 0)
    np.testing.assert_allclose(X[0], expected)


def test_invalid_patch_size_raises(image):
    with pytest.raises(ValueError):
        build_patch_features(image, patch=4)


def test_non_grayscale_raises():
    rgb = np.zeros((10, 10, 3), dtype=np.uint8)
    with pytest.raises(ValueError):
        build_patch_features(rgb)


def test_empty_image_raises():
    with pytest.raises(ValueError):
        build_patch_features(np.array([], dtype=np.uint8))


def test_image_too_small_for_patch_raises():
    small = np.zeros((3, 3), dtype=np.uint8)
    with pytest.raises(ValueError):
        build_patch_features(small, patch=7)
