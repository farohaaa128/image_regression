import time
import numpy as np
from sklearn.linear_model import LinearRegression


def train_predict(X, y, shape, train_ratio=0.8, seed=42):
    """Fit LinearRegression on a random subset of pixels, predict ALL pixels.

    Args:
        X: (H*W, n_features) features, row-major pixel order.
        y: (H*W,) targets in [0, 1] for grayscale, or (H*W, C) for color
            (LinearRegression fits all channels at once).
        shape: img.shape, (H, W) or (H, W, C), used to rebuild the image.
        train_ratio: fraction of pixels used for training (1.0 = all).
        seed: random seed for the train/test pixel split.

    Returns:
        dict with
          pred_img   uint8 (H, W)  reconstructed image
          train_mask bool (H, W)   True where the pixel was used for training
          fit_time   float         training time in seconds
          train_mse, test_mse      MSE on the 0-255 scale (test_mse is None
                                   when train_ratio == 1.0)
          model                    the fitted LinearRegression
    """
    h, w = shape[:2]
    n = h * w
    if X.shape[0] != n or y.shape[0] != n:
        raise ValueError("X and y must have H*W rows")

    rng = np.random.default_rng(seed)
    train_mask = np.zeros(n, dtype=bool)
    n_train = max(1, int(round(train_ratio * n)))
    train_mask[rng.choice(n, size=n_train, replace=False)] = True

    model = LinearRegression()
    t0 = time.perf_counter()
    model.fit(X[train_mask], y[train_mask])
    fit_time = time.perf_counter() - t0

    pred = np.clip(model.predict(X), 0.0, 1.0) * 255.0
    out_shape = (h, w) if y.ndim == 1 else (h, w, y.shape[1])
    pred_img = np.rint(pred).astype(np.uint8).reshape(out_shape)

    y255 = y * 255.0
    train_mse = float(np.mean((y255[train_mask] - pred[train_mask]) ** 2))
    test_mse = None
    if not train_mask.all():
        test_mse = float(np.mean((y255[~train_mask] - pred[~train_mask]) ** 2))

    return {
        "pred_img": pred_img,
        "train_mask": train_mask.reshape(h, w),
        "fit_time": fit_time,
        "train_mse": train_mse,
        "test_mse": test_mse,
        "model": model,
    }
