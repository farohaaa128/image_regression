
import numpy as np
import pytest

from model import train_predict


def test_train_predict_grayscale():
    X = np.array([
        [0], [1], [2], [3],
        [4], [5]
    ], dtype=float)

    y = np.array([
        0, 0.2, 0.4, 0.6, 0.8, 1
    ])

    result = train_predict(
        X, y, (2, 3),
        train_ratio=0.67,
        seed=42
    )

    assert result["pred_img"].shape == (2, 3)
    assert result["pred_img"].dtype == np.uint8
    assert result["train_mask"].shape == (2, 3)
    assert result["n_train"] == 4
    assert result["n_test"] == 2
    assert result["test_mse"] is not None


def test_train_predict_color():
    X = np.array([
        [0], [1], [2], [3]
    ], dtype=float)

    y = np.array([
        [0.1, 0.2, 0.3],
        [0.2, 0.3, 0.4],
        [0.3, 0.4, 0.5],
        [0.4, 0.5, 0.6]
    ])

    result = train_predict(
        X, y, (2, 2, 3),
        train_ratio=1
    )

    assert result["pred_img"].shape == (2, 2, 3)
    assert result["pred_img"].dtype == np.uint8
    assert result["n_train"] == 4
    assert result["n_test"] == 0
    assert result["test_mse"] is None


def test_train_predict_ratio_one():
    X = np.arange(4).reshape(-1, 1)
    y = np.array([0, 0.2, 0.4, 0.6])

    result = train_predict(
        X, y, (2, 2),
        train_ratio=1
    )

    assert result["n_train"] == 4
    assert result["n_test"] == 0
    assert result["test_mse"] is None


def test_train_predict_reproducible():
    X = np.arange(6).reshape(-1, 1)
    y = np.linspace(0, 1, 6)

    result1 = train_predict(X, y, (2, 3), seed=42)
    result2 = train_predict(X, y, (2, 3), seed=42)

    assert np.array_equal(
        result1["train_mask"],
        result2["train_mask"]
    )


def test_train_predict_invalid_X_type():
    X = [[1], [2], [3], [4]]
    y = np.array([0, 0.2, 0.4, 0.6])

    with pytest.raises(TypeError):
        train_predict(X, y, (2, 2))


def test_train_predict_invalid_y_dimensions():
    X = np.arange(4).reshape(-1, 1)
    y = np.zeros((2, 2, 1))

    with pytest.raises(ValueError):
        train_predict(X, y, (2, 2))


def test_train_predict_invalid_ratio():
    X = np.arange(4).reshape(-1, 1)
    y = np.zeros(4)

    with pytest.raises(ValueError):
        train_predict(X, y, (2, 2), train_ratio=0)


def test_train_predict_ratio_greater_than_one():
    X = np.arange(4).reshape(-1, 1)
    y = np.zeros(4)

    with pytest.raises(ValueError):
        train_predict(X, y, (2, 2), train_ratio=1.5)


def test_train_predict_mismatched_X_rows():
    X = np.arange(3).reshape(-1, 1)
    y = np.zeros(4)

    with pytest.raises(ValueError):
        train_predict(X, y, (2, 2))


def test_train_predict_mismatched_y_rows():
    X = np.arange(4).reshape(-1, 1)
    y = np.zeros(3)

    with pytest.raises(ValueError):
        train_predict(X, y, (2, 2))


def test_train_predict_nan_values():
    X = np.array([[0], [1], [2], [np.nan]])
    y = np.zeros(4)

    with pytest.raises(ValueError):
        train_predict(X, y, (2, 2))
