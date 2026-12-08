"""run_pipeline(img, config) -> results   (the ONLY function the GUI calls).

Reference implementation. It uses the real project modules when they exist
(noise.py, denoise.py, metrics.py from the other pairs) and falls back to
small built-in versions otherwise, so the GUI runs from day one.
Pair 4 owns this file: swap in / adjust as the other modules get delivered.

config (all keys optional, defaults below):
    noise            none | gaussian | salt_pepper | speckle
    noise_level      0-100
    denoise          none | gaussian | median | bilateral
    ksize            odd int
    equalize         bool
    equalize_method  global | clahe
    mode             coords | patch
    degree           int   (coords mode)
    patch            odd int (patch mode)
    size             max image side in pixels (default 128)
    train_ratio      fraction of pixels used for training (default 0.8)

results:
    original   uint8 (H,W) or (H,W,3)   resized input
    noisy      same, or None            (None = no noise applied)
    denoised   same, or None
    equalized  same, or None
    target     same                     the image the regression was trained on
    pred       same                     reconstructed image
    error_map  uint8 (H,W)              |target - pred| (mean over channels)
    metrics         {"mse","rmse","psnr"}  pred vs ORIGINAL clean image
    metrics_target  {"mse","rmse","psnr"}  pred vs preprocessed target
    info       dict of extra scalars (train_mse, test_mse, fit_time, ...)
    notes      list of human-readable notes for the status bar
"""
import cv2
import numpy as np

from equalize import equalize
from features import build_features
from model import train_predict

DEFAULTS = {
    "noise": "none", "noise_level": 20,
    "denoise": "none", "ksize": 3,
    "equalize": False, "equalize_method": "global",
    "mode": "coords", "degree": 3, "patch": 3,
    "size": 128, "train_ratio": 0.8,
}


# ---------------------------------------------------------------- optional modules
def _optional(module, attr):
    """Return module.attr if the module exists and has it, else None."""
    try:
        fn = getattr(__import__(module), attr, None)
        return fn if callable(fn) else None
    except Exception:
        return None


def _fallback_noise(img, kind, level):
    rng = np.random.default_rng(0)  # fixed seed -> reproducible results
    if kind == "salt_pepper":
        out = img.copy()
        m = rng.random(img.shape[:2])
        amount = level / 500.0      # level 100 -> 20% of pixels
        out[m < amount / 2] = 0
        out[m > 1 - amount / 2] = 255
        return out
    f = img.astype(np.float64)
    if kind == "gaussian":
        f = f + rng.normal(0, level, f.shape)
    elif kind == "speckle":
        f = f + f * rng.normal(0, level / 100.0, f.shape)
    else:
        raise ValueError(f"Unknown noise type: {kind!r}")
    return np.clip(f, 0, 255).astype(np.uint8)


def _fallback_denoise(img, method, ksize):
    k = max(3, int(ksize) | 1)  # odd, >= 3
    if method == "gaussian":
        return cv2.GaussianBlur(img, (k, k), 0)
    if method == "median":
        return cv2.medianBlur(img, k)
    if method == "bilateral":
        return cv2.bilateralFilter(img, 9, 75, 75)
    raise ValueError(f"Unknown denoise method: {method!r}")


def _fallback_evaluate(a, b):
    d = a.astype(np.float64) - b.astype(np.float64)
    mse = float(np.mean(d ** 2))
    rmse = mse ** 0.5
    psnr = float("inf") if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)
    return {"mse": mse, "rmse": rmse, "psnr": float(psnr)}


def _add_noise(img, kind, level):
    fn = _optional("noise", "add_noise")
    return fn(img, kind, level) if fn else _fallback_noise(img, kind, level)


def _denoise(img, method, ksize):
    fn = _optional("denoise", "denoise")
    return fn(img, method, ksize) if fn else _fallback_denoise(img, method, ksize)


def _evaluate(a, b):
    fn = _optional("metrics", "evaluate")
    return fn(a, b) if fn else _fallback_evaluate(a, b)


# ---------------------------------------------------------------- main entry

def _prepare(img, size, to_gray, notes):
    img = np.asarray(img)

    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)

    # Regression features require a 2D grayscale image.
    if img.ndim == 3:
        if img.shape[2] == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        elif img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
        else:
            raise ValueError(
                f"Expected 1, 3, or 4 channels, got {img.shape[2]}"
            )

        notes.append("Color image converted to grayscale.")

    if img.ndim != 2:
        raise ValueError(
            f"Expected a 2D grayscale image, got shape {img.shape}"
        )

    if size <= 0:
        raise ValueError("Image size must be greater than zero.")

    h, w = img.shape
    scale = size / max(h, w)

    if scale < 1:
        img = cv2.resize(
            img,
            (max(1, round(w * scale)), max(1, round(h * scale))),
            interpolation=cv2.INTER_AREA
        )

    return img



def run_pipeline(img, config):
    cfg = {**DEFAULTS, **(config or {})}
    notes = []
    original = _prepare(img, int(cfg["size"]), cfg["mode"] == "patch", notes)

    noisy = denoised = equalized = None
    work = original
    if cfg["noise"] != "none":
        noisy = _add_noise(work, cfg["noise"], cfg["noise_level"])
        work = noisy
    if cfg["denoise"] != "none":
        denoised = _denoise(work, cfg["denoise"], cfg["ksize"])
        work = denoised
    if cfg["equalize"]:
        equalized = equalize(work, cfg["equalize_method"])
        work = equalized
    target = work

    X, y = build_features(target, cfg["mode"], cfg["degree"], cfg["patch"])
    r = train_predict(X, y, target.shape, cfg["train_ratio"])
    pred = r["pred_img"]

    err = np.abs(target.astype(np.float64) - pred.astype(np.float64))
    if err.ndim == 3:
        err = err.mean(axis=2)

    return {
        "original": original, "noisy": noisy, "denoised": denoised,
        "equalized": equalized, "target": target, "pred": pred,
        "error_map": np.clip(np.rint(err), 0, 255).astype(np.uint8),
        "metrics": _evaluate(original, pred),
        "metrics_target": _evaluate(target, pred),
        "info": {
            "train_mse": r["train_mse"], "test_mse": r["test_mse"],
            "fit_time": r["fit_time"], "n_features": int(X.shape[1]),
            "n_pixels": int(X.shape[0]), "image_shape": tuple(target.shape),
        },
        "notes": notes,
    }
