"""Make a page harder to read without changing what it says."""

import io

import numpy as np
from PIL import Image, ImageFilter


def blur(im, rng):
    return im.filter(ImageFilter.GaussianBlur(im.width / rng.uniform(550, 800)))


def skew(im, rng):
    return im.rotate(rng.choice((-1, 1)) * rng.uniform(4, 11), Image.BICUBIC, expand=True, fillcolor="white")


def photocopy(im, rng):
    g = np.asarray(im.convert("L"), float)
    noise = np.random.default_rng(rng.getrandbits(32))
    g = (g - 128) * 1.9 + 150 + noise.normal(0, 22, g.shape)
    g[noise.random(g.shape) < 0.004] = 0
    for _ in range(3):
        x = noise.integers(0, g.shape[1] - 3)
        g[:, x : x + 2] -= 70
    return Image.fromarray(g.clip(0, 255).astype("uint8")).convert("RGB")


def lowres(im, rng):
    w = rng.randint(620, 760)
    small = im.resize((w, round(im.height * w / im.width)), Image.BILINEAR)
    data = io.BytesIO()
    small.save(data, "JPEG", quality=28)
    return Image.open(data).convert("RGB")


DAMAGE = dict(blur=blur, skew=skew, photocopy=photocopy, lowres=lowres)
