import csv
import os

import matplotlib.pyplot as plt
import numpy as np

from data_loader import load_sample
from denoise import denoise
from noise import add_noise

SAMPLE_NAMES = ["checkerboard.png", "geometric_shapes.png", "gradient_smooth.png",
                "low_contrast.png", "sine_waves.png", "textured_grid.png"]
SHOW_SAMPLE = "geometric_shapes.png"
NOISE_SETTINGS = [("gaussian", 20), ("salt_pepper", 10), ("speckle", 20)]
METHODS = ["gaussian", "median", "bilateral"]
KSIZE = 3
TRIALS = 3
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IMG_DIR = os.path.join(BASE_DIR, "results", "images")
CSV_PATH = os.path.join(BASE_DIR, "results", "denoise_results.csv")


# TODO: temporary stub until Team 3 delivers metrics.py.
# When metrics.py is merged, delete this function and use: from metrics import psnr
def psnr(a, b):
    """PSNR in dB between two uint8 images (higher is better). Returns float."""
    mse = np.mean((np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)) ** 2)
    return float("inf") if mse == 0 else float(10 * np.log10(255.0 ** 2 / mse))


def compare_methods():
    """Average PSNR over all sample images and TRIALS noise seeds; save results to CSV."""
    rows = []
    for kind, level in NOISE_SETTINGS:
        sums = {"noisy": 0.0, **{m: 0.0 for m in METHODS}}
        count = 0
        for name in SAMPLE_NAMES:
            clean = load_sample(name)
            for trial in range(TRIALS):
                np.random.seed(trial)
                noisy = add_noise(clean, kind=kind, level=level)
                sums["noisy"] += psnr(clean, noisy)
                for m in METHODS:
                    sums[m] += psnr(clean, denoise(noisy, method=m, ksize=KSIZE))
                count += 1
        rows.append({"noise": f"{kind}={level}", **{k: round(v / count, 2) for k, v in sums.items()}})

    os.makedirs(os.path.dirname(CSV_PATH), exist_ok=True)
    with open(CSV_PATH, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["noise", "noisy", *METHODS])
        writer.writeheader()
        writer.writerows(rows)

    print(f"{'noise':<16}{'noisy':>8}" + "".join(f"{m:>10}" for m in METHODS))
    for r in rows:
        print(f"{r['noise']:<16}{r['noisy']:>8.2f}" + "".join(f"{r[m]:>10.2f}" for m in METHODS))
    print("Saved:", CSV_PATH)


def show_before_after(base, kind, level):
    """Show original, noisy and denoised images with PSNR in titles, and save the figure."""
    np.random.seed(0)
    noisy = add_noise(base, kind=kind, level=level)
    panels = [("Original", base), (f"Noisy ({kind}={level})\nPSNR {psnr(base, noisy):.2f} dB", noisy)]
    for m in METHODS:
        out = denoise(noisy, method=m, ksize=KSIZE)
        panels.append((f"{m} (k={KSIZE})\nPSNR {psnr(base, out):.2f} dB", out))

    fig, axes = plt.subplots(1, len(panels), figsize=(3.2 * len(panels), 3.8))
    for ax, (title, img) in zip(axes, panels):
        ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    plt.tight_layout()

    os.makedirs(IMG_DIR, exist_ok=True)
    path = os.path.join(IMG_DIR, f"denoise_{kind}.png")
    fig.savefig(path, dpi=120)
    print("Saved:", path)
    plt.show()


if __name__ == "__main__":
    compare_methods()
    base = load_sample(SHOW_SAMPLE)
    for kind, level in NOISE_SETTINGS:
        show_before_after(base, kind, level)
