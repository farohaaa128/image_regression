import matplotlib.pyplot as plt

from data_loader import load_sample
from denoise import denoise_image
from noise import add_noise

SAMPLE_NAME = "geometric_shapes.png"
NOISE_KIND = "salt_pepper"
NOISE_LEVEL = 15
KSIZE = 3

base = load_sample(SAMPLE_NAME)
noisy = add_noise(base, kind=NOISE_KIND, level=NOISE_LEVEL)

panels = [
    ("Original", base),
    (f"Noisy ({NOISE_KIND}={NOISE_LEVEL})", noisy),
    (f"Median (k={KSIZE})", denoise_image(noisy, method="median", ksize=KSIZE)),
    (f"Gaussian (k={KSIZE})", denoise_image(noisy, method="gaussian", ksize=KSIZE)),
    (f"Mean (k={KSIZE})", denoise_image(noisy, method="mean", ksize=KSIZE)),
    (f"Bilateral (k={KSIZE})", denoise_image(noisy, method="bilateral", ksize=KSIZE)),
]

fig, axes = plt.subplots(2, 3, figsize=(12, 7))
for ax, (title, img) in zip(axes.ravel(), panels):
    ax.imshow(img, cmap="gray", vmin=0, vmax=255)
    ax.set_title(title)
    ax.axis("off")

plt.tight_layout()
plt.show()