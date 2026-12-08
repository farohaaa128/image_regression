"""Feature engineering. This file has the COORDINATE part (Person 4).

The patch-based part is written by the other member of Pair 2 and is
plugged in through build_features(mode="patch").

Every public function validates its inputs and raises:
    TypeError  - wrong type or dtype (e.g. a float image, a list, degree="3")
    ValueError - right type but unusable value (wrong ndim, empty, degree < 1)
"""
import numpy as np
from sklearn.preprocessing import PolynomialFeatures


def _is_int(v):
    """True for int / numpy integer, False for bool and everything else."""
    return isinstance(v, (int, np.integer)) and not isinstance(v, bool)


def validate_image(img, name="img"):
    """Check that img is a non-empty uint8 array of shape (H, W) or (H, W, 3).

    Raises:
        TypeError:  img is not a numpy array, or its dtype is not uint8.
        ValueError: wrong number of dimensions, wrong channel count, or empty.
    """
    if not isinstance(img, np.ndarray):
        raise TypeError(f"{name} must be a numpy array, got {type(img).__name__}")
    if img.dtype != np.uint8:
        raise TypeError(f"{name} must have dtype uint8, got {img.dtype} "
                        "(convert with np.clip(img, 0, 255).astype(np.uint8))")
    if not (img.ndim == 2 or (img.ndim == 3 and img.shape[2] == 3)):
        raise ValueError(f"{name} must have shape (H, W) or (H, W, 3), "
                         f"got {img.shape}")
    if img.shape[0] == 0 or img.shape[1] == 0:
        raise ValueError(f"{name} is empty: shape {img.shape}")


def validate_shape(shape):
    """Check an image shape (H, W) or (H, W, C) and return it as a tuple of ints.

    Raises:
        TypeError:  shape is not a sequence of integers.
        ValueError: length is not 2 or 3, or any dimension is < 1.
    """
    try:
        dims = tuple(shape)
    except TypeError:
        raise TypeError("shape must be a tuple (H, W) or (H, W, C), "
                        f"got {type(shape).__name__}") from None
    if not all(_is_int(d) for d in dims):
        raise TypeError(f"shape entries must be integers, got {shape!r}")
    if len(dims) not in (2, 3):
        raise ValueError(f"shape must be (H, W) or (H, W, C), got {shape!r}")
    if any(d < 1 for d in dims):
        raise ValueError(f"shape dimensions must be >= 1, got {shape!r}")
    return dims


def validate_degree(degree):
    """degree must be an integer >= 1."""
    if not _is_int(degree):
        raise TypeError(f"degree must be an integer, got {degree!r}")
    if degree < 1:
        raise ValueError(f"degree must be >= 1, got {degree}")


def validate_patch(patch):
    """patch must be an odd integer >= 3 (3, 5, 7, ...)."""
    if not _is_int(patch):
        raise TypeError(f"patch must be an integer, got {patch!r}")
    if patch < 3 or patch % 2 == 0:
        raise ValueError(f"patch must be an odd integer >= 3, got {patch}")


def get_targets(img):
    """Pixel values as the regression target y, normalized to [0, 1].

    Grayscale (H, W)    -> y of shape (H*W,)
    Color     (H, W, 3) -> y of shape (H*W, 3)  (one column per channel)
    Row order is row-major and matches the rows of X.

    Raises: TypeError / ValueError, see validate_image.
    """
    validate_image(img)
    f = img.astype(np.float64) / 255.0
    return f.ravel() if f.ndim == 2 else f.reshape(-1, f.shape[2])


def build_coord_features(shape, degree=3):
    """Polynomial features of normalized (x, y) pixel coordinates.

    Args:
        shape: img.shape, either (H, W) or (H, W, C). Only H and W are used;
            the coordinates are the same for every color channel.
        degree: polynomial degree, integer >= 1 (1 = plain linear in x and y).

    Returns:
        X of shape (H*W, n_features). Row i is the pixel at
        (row, col) = divmod(i, W).

    Raises: TypeError / ValueError, see validate_shape and validate_degree.
    """
    h, w = validate_shape(shape)[:2]
    validate_degree(degree)
    ys, xs = np.meshgrid(np.linspace(0, 1, h), np.linspace(0, 1, w), indexing="ij")
    coords = np.column_stack([xs.ravel(), ys.ravel()])
    # include_bias=False: LinearRegression already fits an intercept
    return PolynomialFeatures(degree=degree, include_bias=False).fit_transform(coords)


def build_features(img, mode="coords", degree=3, patch=3):
    """Return (X, y) for the chosen mode.

    mode="coords": coordinate + polynomial features (this file).
    mode="patch":  neighbourhood features (other member's module);
                   grayscale only, patch must be an odd integer >= 3.

    The image is validated first: uint8, (H, W) or (H, W, 3), non-empty.
    """
    validate_image(img)
    if mode == "coords":
        return build_coord_features(img.shape, degree), get_targets(img)
    if mode == "patch":
        if img.ndim != 2:
            raise ValueError("patch mode supports grayscale only; "
                             "convert with cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)")
        validate_patch(patch)
        from features_patch import build_patch_features  # other member
        return build_patch_features(img, patch)
    raise ValueError(f"Unknown mode: {mode!r} (use 'coords' or 'patch')")

