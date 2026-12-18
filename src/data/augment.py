"""Query-style augmentations that turn clean catalogue shots into "phone photos".

Used twice: to build the synthetic query set (section 3.3) and on training anchors
(section 5.3) so the model learns invariance to clutter and viewpoint. Pure PIL +
numpy so it runs anywhere, deterministic given a ``numpy.random.Generator``.
"""

from __future__ import annotations

import io
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter


@dataclass
class AugmentConfig:
    crop_scale: tuple[float, float] = (0.55, 1.0)
    p_background: float = 0.8
    p_clutter: float = 0.6
    max_rotation: float = 12.0
    perspective: float = 0.12
    brightness: float = 0.3
    contrast: float = 0.3
    saturation: float = 0.3
    p_tint: float = 0.4
    p_blur: float = 0.5
    max_blur_radius: float = 1.6
    jpeg_quality: tuple[int, int] = (30, 90)
    white_threshold: int = 235


def _random_background(size: tuple[int, int], rng: np.random.Generator) -> Image.Image:
    """A wall/floor-like background: two-tone gradient plus noise and optional stripes."""
    w, h = size
    top = rng.integers(60, 230, 3)
    bottom = rng.integers(30, 200, 3)
    horizon = rng.uniform(0.45, 0.8)
    ys = np.linspace(0, 1, h)[:, None, None]
    grad = np.where(ys < horizon, top * (1 - 0.3 * ys), bottom * (0.8 + 0.2 * ys))
    img = np.broadcast_to(grad, (h, w, 3)).astype(np.float32)
    img = img + rng.normal(0, rng.uniform(3, 15), img.shape)
    if rng.random() < 0.4:  # floorboards / wallpaper stripes
        period = int(rng.integers(8, 40))
        stripes = ((np.arange(w) // period) % 2)[None, :, None] * rng.uniform(-25, 25)
        img = img + stripes
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))


def _add_clutter(img: Image.Image, rng: np.random.Generator, n_max: int = 4) -> Image.Image:
    """Random occluding/background objects (rectangles, ellipses) near the borders."""
    img = img.copy()
    draw = ImageDraw.Draw(img)
    w, h = img.size
    for _ in range(int(rng.integers(1, n_max + 1))):
        cw, ch = int(w * rng.uniform(0.1, 0.35)), int(h * rng.uniform(0.1, 0.35))
        # Bias towards the edges so the product is partially, not fully, occluded.
        x = int(rng.choice([rng.uniform(-0.1, 0.15), rng.uniform(0.7, 0.95)]) * w)
        y = int(rng.uniform(0, 0.9) * h)
        color = tuple(int(c) for c in rng.integers(0, 255, 3))
        shape = draw.ellipse if rng.random() < 0.5 else draw.rectangle
        shape([x, y, x + cw, y + ch], fill=color)
    return img


def replace_white_background(
    img: Image.Image, background: Image.Image, threshold: int = 235
) -> Image.Image:
    """Swap near-white studio background pixels for ``background``."""
    arr = np.asarray(img.convert("RGB"))
    mask = (arr >= threshold).all(axis=-1)
    mask_img = Image.fromarray((mask * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1))
    return Image.composite(background.resize(img.size), img.convert("RGB"), mask_img)


def _perspective_coeffs(src: list[tuple[float, float]], dst: list[tuple[float, float]]) -> list[float]:
    a = []
    for (x, y), (u, v) in zip(dst, src):
        a.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        a.append([0, 0, 0, x, y, 1, -v * x, -v * y])
    b = np.array(src, dtype=np.float64).reshape(8)
    return np.linalg.solve(np.array(a, dtype=np.float64), b).tolist()


def random_perspective(img: Image.Image, rng: np.random.Generator, distortion: float, fill) -> Image.Image:
    w, h = img.size
    d = distortion
    corners = [(0, 0), (w, 0), (w, h), (0, h)]
    jittered = [
        (x + rng.uniform(-d, d) * w, y + rng.uniform(-d, d) * h) for x, y in corners
    ]
    coeffs = _perspective_coeffs(corners, jittered)
    return img.transform(img.size, Image.Transform.PERSPECTIVE, coeffs, Image.Resampling.BILINEAR, fillcolor=fill)


def random_crop(img: Image.Image, rng: np.random.Generator, scale: tuple[float, float]) -> Image.Image:
    w, h = img.size
    s = rng.uniform(*scale)
    cw, ch = max(8, int(w * np.sqrt(s) * rng.uniform(0.9, 1.1))), max(8, int(h * np.sqrt(s) * rng.uniform(0.9, 1.1)))
    cw, ch = min(cw, w), min(ch, h)
    x = int(rng.integers(0, w - cw + 1))
    y = int(rng.integers(0, h - ch + 1))
    return img.crop((x, y, x + cw, y + ch)).resize((w, h), Image.Resampling.BILINEAR)


def jpeg_roundtrip(img: Image.Image, quality: int) -> Image.Image:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=int(quality))
    buf.seek(0)
    return Image.open(buf).convert("RGB")


class QueryAugmenter:
    """Simulate a real-world query photo from a clean catalogue image."""

    def __init__(self, config: AugmentConfig | None = None, seed: int | None = None):
        self.cfg = config or AugmentConfig()
        self.rng = np.random.default_rng(seed)

    def __call__(self, img: Image.Image, rng: np.random.Generator | None = None) -> Image.Image:
        rng = rng or self.rng
        cfg = self.cfg
        img = img.convert("RGB")

        if rng.random() < cfg.p_background:
            img = replace_white_background(img, _random_background(img.size, rng), cfg.white_threshold)
        if rng.random() < cfg.p_clutter:
            img = _add_clutter(img, rng)

        fill = tuple(int(v) for v in np.asarray(img).reshape(-1, 3).mean(0))
        if cfg.perspective > 0:
            img = random_perspective(img, rng, cfg.perspective, fill)
        if cfg.max_rotation > 0:
            img = img.rotate(rng.uniform(-cfg.max_rotation, cfg.max_rotation), Image.Resampling.BILINEAR, fillcolor=fill)
        img = random_crop(img, rng, cfg.crop_scale)

        img = ImageEnhance.Brightness(img).enhance(1 + rng.uniform(-cfg.brightness, cfg.brightness))
        img = ImageEnhance.Contrast(img).enhance(1 + rng.uniform(-cfg.contrast, cfg.contrast))
        img = ImageEnhance.Color(img).enhance(1 + rng.uniform(-cfg.saturation, cfg.saturation))
        if rng.random() < cfg.p_tint:  # warm/cool indoor lighting cast
            tint = np.array([1.0, 1.0, 1.0]) + rng.uniform(-0.08, 0.08, 3)
            img = Image.fromarray(np.clip(np.asarray(img) * tint, 0, 255).astype(np.uint8))
        if rng.random() < cfg.p_blur:
            img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, cfg.max_blur_radius)))
        return jpeg_roundtrip(img, rng.integers(*cfg.jpeg_quality))
