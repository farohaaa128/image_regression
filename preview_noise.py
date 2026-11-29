import matplotlib.pyplot as plt
from data_loader import load_sample
from noise import add_noise

SAMPLE_NAME = "geometric_shapes.png"

GAUSSIAN_LEVEL = 20
SALT_PEPPER_LEVEL = 10
SPECKLE_LEVEL = 20

base = load_sample(SAMPLE_NAME)

noisy_gauss = add_noise(base, kind="gaussian", level=GAUSSIAN_LEVEL)
noisy_sp = add_noise(base, kind="salt_pepper", level=SALT_PEPPER_LEVEL)
noisy_speckle = add_noise(base, kind="speckle", level=SPECKLE_LEVEL)

titles_and_imgs = [
    ("Original", base),
    (f"Gaussian (level={GAUSSIAN_LEVEL})", noisy_gauss),
    (f"Salt & Pepper (level={SALT_PEPPER_LEVEL})", noisy_sp),
    (f"Speckle (level={SPECKLE_LEVEL})", noisy_speckle),
]

fig, axes = plt.subplots(1, 4, figsize=(14, 4))
for ax, (title, img) in zip(axes, titles_and_imgs):
    ax.imshow(img, cmap="gray", vmin=0, vmax=255)
    ax.set_title(title)
    ax.axis("off")

plt.tight_layout()
plt.show()