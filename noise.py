import numpy as np


def add_noise(img, kind="gaussian", level=20):
    """Add noise ('none', 'gaussian', 'salt_pepper', 'speckle') to a grayscale image."""
    if img is None:
        raise ValueError("Input image cannot be None.")

    arr = np.asarray(img)
    if arr.ndim != 2:
        raise ValueError(f"Expected a 2D grayscale image (H, W), got shape {arr.shape}.")

    kind_normalized = kind.strip().lower() if isinstance(kind, str) else "none"
    img_float = arr.astype(np.float32)

    if kind_normalized == "none":
        return np.clip(img_float, 0, 255).astype(np.uint8)

    if kind_normalized == "gaussian":
        sigma = max(0.0, float(level))
        noise = np.random.normal(loc=0.0, scale=sigma, size=arr.shape)
        noisy = img_float + noise
        return np.clip(noisy, 0, 255).astype(np.uint8)

    if kind_normalized == "salt_pepper":
        # Convert level (e.g., 0..100 or 0.0..1.0) into a valid proportion in [0.0, 1.0]
        lvl = float(level)
        prob = lvl / 100.0 if lvl > 1.0 else lvl
        prob = np.clip(prob, 0.0, 1.0)

        noisy = arr.copy()
        random_mask = np.random.rand(*arr.shape)
        half_prob = prob / 2.0

        noisy[random_mask < half_prob] = 0
        noisy[(random_mask >= half_prob) & (random_mask < prob)] = 255
        return noisy.astype(np.uint8)

    if kind_normalized == "speckle":
        sigma = max(0.0, float(level)) / 100.0
        noise = np.random.normal(loc=0.0, scale=sigma, size=arr.shape)
        noisy = img_float + img_float * noise
        return np.clip(noisy, 0, 255).astype(np.uint8)

    raise ValueError(
        f"Unsupported noise kind '{kind}'. Expected one of: 'none', 'gaussian', 'salt_pepper', 'speckle'."
    )