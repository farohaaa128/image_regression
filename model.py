"""Linear Regression training, prediction and image reconstruction (Person 4).

train_predict validates its inputs and raises:
    TypeError  - wrong type / dtype (list instead of ndarray, string ratio...)
    ValueError - bad value (ratio outside (0, 1], NaN, wrong ndim, size mismatch)
"""
import time
import warnings

import numpy as np
from sklearn.linear_model import LinearRegression

from features import validate_shape


def _check_array(a, name, ndims):
    """Non-empty, finite, real-numeric ndarray with ndim in `ndims`."""
    if not isinstance(a, np.ndarray):
        raise TypeError(f"{name} must be a numpy array, got {type(a).__name__}")
    if not np.issubdtype(a.dtype, np.number) or np.iscomplexobj(a):
        raise TypeError(f"{name} must have a real numeric dtype, got {a.dtype}")
    if a.ndim not in ndims:
        want = " or ".join(f"{d}-D" for d in ndims)
        raise ValueError(f"{name} must be {want}, got {a.ndim}-D shape {a.shape}")
    if a.size == 0:
        raise ValueError(f"{name} is empty: shape {a.shape}")
    if not np.isfinite(a).all():
        raise ValueError(f"{name} contains NaN or infinity")


def _check_ratio(r):
    """train_ratio must be a real number with 0 < r <= 1."""
    if isinstance(r, bool) or not isinstance(r, (int, float, np.integer, np.floating)):
        raise TypeError(f"train_ratio must be a number, got {r!r}")
    if not np.isfinite(r) or not (0 < r <= 1):
        raise ValueError(f"train_ratio must satisfy 0 < train_ratio <= 1, got {r}")


def _split_size(n, ratio):
    """Number of training samples out of n.

    - ratio == 1.0           -> all n samples, no test set
    - ratio < 1.0, n >= 2    -> at least 1 train AND at least 1 test sample
                                (so tiny datasets / ratios close to 1 still
                                give a usable test set)
    - n == 1                 -> the single sample is used for training
    """
    if n == 1 or ratio == 1:
        return n
    return min(max(int(round(ratio * n)), 1), n - 1)


def train_predict(X, y, shape, train_ratio=0.8, seed=42):
    """Fit LinearRegression on a random subset of pixels, predict ALL pixels.

    Args:
        X: (H*W, n_features) float/int array, row-major pixel order.
        y: (H*W,) targets in [0, 1] for grayscale, or (H*W, C) for color
            (LinearRegression fits all channels at once).
        shape: img.shape, (H, W) or (H, W, C), used to rebuild the image.
            If it has a channel entry it must match y (C == 1 for 1-D y).
        train_ratio: fraction of pixels used for training, 0 < r <= 1
            (1.0 = train on everything, no test set).
        seed: random seed for the train/test pixel split.

    Returns:
        dict with
          pred_img   uint8, shape (H, W) or (H, W, C)  reconstructed image
          train_mask bool (H, W)   True where the pixel was used for training
          n_train, n_test          sample counts (n_test == 0: no test set)
          fit_time   float         training time in seconds
          train_mse, test_mse      MSE on the 0-255 scale; test_mse is None
                                   when there are no test samples
          model                    the fitted LinearRegression

    Edge cases:
        * 1 sample, or train_ratio == 1  -> no test set, test_mse is None.
          (A single sample also emits a UserWarning.)
        * train_ratio < 1 with >= 2 samples always keeps >= 1 test sample.
        * Fewer training samples than features emits a UserWarning: the
          least-squares solution is then not unique.

    Raises:
        TypeError / ValueError for invalid inputs (see module docstring).
    """
    dims = validate_shape(shape)
    h, w = dims[:2]
    n = h * w
    _check_array(X, "X", (2,))
    _check_array(y, "y", (1, 2))
    _check_ratio(train_ratio)

    if X.shape[0] != n:
        raise ValueError(f"X has {X.shape[0]} rows but shape {tuple(dims)} "
                         f"needs H*W = {n}")
    if y.shape[0] != n:
        raise ValueError(f"y has {y.shape[0]} rows but shape {tuple(dims)} "
                         f"needs H*W = {n}")
    channels = 1 if y.ndim == 1 else y.shape[1]
    if len(dims) == 3 and dims[2] != channels:
        raise ValueError(f"shape {tuple(dims)} has {dims[2]} channel(s) but y "
                         f"has {channels}")

    n_train = _split_size(n, train_ratio)
    if n == 1:
        warnings.warn("only 1 sample: no test samples are available, "
                      "test_mse will be None", UserWarning, stacklevel=2)
    if n_train < X.shape[1]:
        warnings.warn(f"fewer training samples ({n_train}) than features "
                      f"({X.shape[1]}): the fit is underdetermined",
                      UserWarning, stacklevel=2)

    rng = np.random.default_rng(seed)
    train_mask = np.zeros(n, dtype=bool)
    train_mask[rng.choice(n, size=n_train, replace=False)] = True

    model = LinearRegression()
    t0 = time.perf_counter()
    model.fit(X[train_mask], y[train_mask])
    fit_time = time.perf_counter() - t0

    pred = np.clip(model.predict(X), 0.0, 1.0) * 255.0
    out_shape = (h, w) if y.ndim == 1 else (h, w, channels)
    pred_img = np.rint(pred).astype(np.uint8).reshape(out_shape)

    y255 = y * 255.0
    train_mse = float(np.mean((y255[train_mask] - pred[train_mask]) ** 2))
    test_mse = None
    if n_train < n:
        test_mse = float(np.mean((y255[~train_mask] - pred[~train_mask]) ** 2))

    return {
        "pred_img": pred_img,
        "train_mask": train_mask.reshape(h, w),
        "n_train": int(n_train),
        "n_test": int(n - n_train),
        "fit_time": fit_time,
        "train_mse": train_mse,
        "test_mse": test_mse,
        "model": model,
    }
