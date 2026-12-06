"""
The patch-based part is written by the other member of Pair 2 and is
plugged in through build_features(mode="patch").
"""
import numpy as np
from sklearn.preprocessing import PolynomialFeatures


def get_targets(img):
    """Pixel values as the regression target y, normalized to [0, 1].

    Grayscale (H, W)    -> y of shape (H*W,)
    Color     (H, W, C) -> y of shape (H*W, C)  (one column per channel)
    Row order is row-major and matches the rows of X.
    """
    f = img.astype(np.float64) / 255.0
    return f.ravel() if f.ndim == 2 else f.reshape(-1, f.shape[2])


def build_coord_features(shape, degree=3):
    """Polynomial features of normalized (x, y) pixel coordinates.

    Args:
        shape: img.shape, either (H, W) or (H, W, C). Only H and W are used;
            the coordinates are the same for every color channel.
        degree: polynomial degree (1 = plain linear in x and y).

    Returns:
        X of shape (H*W, n_features). Row i is the pixel at
        (row, col) = divmod(i, W).
    """
    h, w = shape[:2]
    ys, xs = np.meshgrid(np.linspace(0, 1, h), np.linspace(0, 1, w), indexing="ij")
    coords = np.column_stack([xs.ravel(), ys.ravel()])
    # include_bias=False: LinearRegression already fits an intercept
    return PolynomialFeatures(degree=degree, include_bias=False).fit_transform(coords)


def build_features(img, mode="coords", degree=3, patch=3):
    """Return (X, y) for the chosen mode.

    mode="coords": coordinate + polynomial features (this file).
    mode="patch":  neighbourhood features (other member's module).
    """
    if mode == "coords":
        return build_coord_features(img.shape, degree), get_targets(img)
    if mode == "patch":
        if img.ndim != 2:
            raise ValueError("patch mode supports grayscale only; "
                             "convert with cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)")
        from features_patch import build_patch_features  # other member
        return build_patch_features(img, patch)
    raise ValueError(f"Unknown mode: {mode!r} (use 'coords' or 'patch')")
