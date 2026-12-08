
import numpy as np
import pytest

from features import (
    validate_image,
    validate_shape,
    validate_degree,
    validate_patch,
    get_targets,
    build_coord_features,
    build_features
)


def test_validate_image_valid_grayscale():
    img = np.zeros((10, 10), dtype=np.uint8)

    validate_image(img)


def test_validate_image_valid_color():
    img = np.zeros((10, 10, 3), dtype=np.uint8)

    validate_image(img)


def test_validate_image_invalid_type():
    img = [[1, 2], [3, 4]]

    with pytest.raises(TypeError):
        validate_image(img)


def test_validate_image_invalid_dtype():
    img = np.zeros((10, 10), dtype=np.float32)

    with pytest.raises(TypeError):
        validate_image(img)


def test_validate_image_invalid_channels():
    img = np.zeros((10, 10, 4), dtype=np.uint8)

    with pytest.raises(ValueError):
        validate_image(img)


def test_validate_shape_valid():
    assert validate_shape((10, 20)) == (10, 20)


def test_validate_shape_invalid_dimension():
    with pytest.raises(ValueError):
        validate_shape((10, 20, 30, 40))


def test_validate_shape_invalid_value():
    with pytest.raises(ValueError):
        validate_shape((10, 0))


def test_validate_degree_valid():
    validate_degree(3)


def test_validate_degree_invalid_type():
    with pytest.raises(TypeError):
        validate_degree("3")


def test_validate_degree_invalid_value():
    with pytest.raises(ValueError):
        validate_degree(0)


def test_validate_patch_valid():
    validate_patch(3)


def test_validate_patch_even_number():
    with pytest.raises(ValueError):
        validate_patch(4)


def test_validate_patch_invalid_value():
    with pytest.raises(ValueError):
        validate_patch(1)


def test_get_targets_grayscale():
    img = np.array(
        [[0, 255], [128, 64]],
        dtype=np.uint8
    )

    y = get_targets(img)

    assert y.shape == (4,)
    assert y.min() >= 0
    assert y.max() <= 1


def test_get_targets_color():
    img = np.zeros((2, 2, 3), dtype=np.uint8)

    y = get_targets(img)

    assert y.shape == (4, 3)


def test_build_coord_features():
    X = build_coord_features((10, 10), degree=2)

    assert X.shape[0] == 100
    assert X.shape[1] == 5


def test_build_coord_features_invalid_degree():
    with pytest.raises(ValueError):
        build_coord_features((10, 10), degree=0)


def test_build_features_coords():
    img = np.zeros((10, 10), dtype=np.uint8)

    X, y = build_features(img, mode="coords")

    assert X.shape[0] == 100
    assert y.shape == (100,)


def test_build_features_invalid_mode():
    img = np.zeros((10, 10), dtype=np.uint8)

    with pytest.raises(ValueError):
        build_features(img, mode="unknown")


def test_build_features_patch_color_image():
    img = np.zeros((10, 10, 3), dtype=np.uint8)

    with pytest.raises(ValueError):
        build_features(img, mode="patch")
