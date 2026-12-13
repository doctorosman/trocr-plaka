"""Bozulma modelleri: eğitimde rastgele dozda veri artırma, testte sabit şiddetli
alt kümeler (bulanık, düşük çözünürlük, gece, eğik, sıkıştırma)."""
from __future__ import annotations

import random

import cv2
import numpy as np
from PIL import Image


def _np(img):
    return np.array(img.convert("RGB"))


def gaussian_blur(a, rng, s=1.0):
    return cv2.GaussianBlur(a, (0, 0), 0.6 + 2.0 * s)


def motion_blur(a, rng, s=1.0):
    k = int(3 + 12 * s) | 1
    ker = np.zeros((k, k), np.float32)
    ker[k // 2, :] = 1.0
    M = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), rng.uniform(-30, 30), 1)
    ker = cv2.warpAffine(ker, M, (k, k))
    ker /= max(ker.sum(), 1e-6)
    return cv2.filter2D(a, -1, ker)


def low_res(a, rng, s=1.0):
    h, w = a.shape[:2]
    target_h = int(np.interp(s, [0, 1], [40, 11]))  # plaka yüksekliği piksel
    f = min(1.0, target_h / h)
    small = cv2.resize(a, (max(4, int(w * f)), max(4, int(h * f))), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def jpeg(a, rng, s=1.0):
    q = int(np.interp(s, [0, 1], [60, 6]))
    ok, enc = cv2.imencode(".jpg", a[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.imdecode(enc, cv2.IMREAD_COLOR)[:, :, ::-1]


def night(a, rng, s=1.0):
    """Karanlık + gürültü + far parlaması."""
    f = a.astype(np.float32) / 255.0
    f = np.power(f, 1.0 + 1.8 * s) * (1.0 - 0.6 * s)
    f[..., 2] *= 0.9  # hafif sarı ton (sodyum lamba)
    h, w = f.shape[:2]
    if rng.random() < 0.8:
        cx, cy = rng.uniform(0, w), rng.uniform(0, h)
        rad = rng.uniform(0.15, 0.45) * w
        yy, xx = np.mgrid[0:h, 0:w]
        glare = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * rad ** 2)) * (0.45 * s)
        f = f + glare[..., None]
    f = f + np.random.default_rng(rng.randint(0, 2**31)).normal(0, 0.03 + 0.06 * s, f.shape)
    return np.clip(f * 255, 0, 255).astype(np.uint8)


def oblique(a, rng, s=1.0):
    """Eğik bakış açısı: güçlü perspektif + yatay sıkışma."""
    h, w = a.shape[:2]
    d = s * 0.35
    side = rng.choice([-1, 1])
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    if side > 0:
        dst = np.float32([[0, 0], [w, d * h], [w, h - d * h], [0, h]])
    else:
        dst = np.float32([[0, d * h], [w, 0], [w, h], [0, h - d * h]])
    M = cv2.getPerspectiveTransform(src, dst)
    out = cv2.warpPerspective(a, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
    sh = cv2.getRotationMatrix2D((w / 2, h / 2), side * 8 * s, 1.0)
    return cv2.warpAffine(out, sh, (w, h), borderMode=cv2.BORDER_REPLICATE)


def brightness_contrast(a, rng, s=1.0):
    alpha = rng.uniform(1 - 0.5 * s, 1 + 0.4 * s)
    beta = rng.uniform(-60 * s, 60 * s)
    return cv2.convertScaleAbs(a, alpha=alpha, beta=beta)


def occlusion(a, rng, s=1.0):
    a = a.copy()
    h, w = a.shape[:2]
    ow, oh = int(w * rng.uniform(0.03, 0.10) * (0.5 + s)), int(h * rng.uniform(0.2, 0.6))
    x, y = rng.randint(0, max(1, w - ow)), rng.randint(0, max(1, h - oh))
    a[y:y + oh, x:x + ow] = rng.randint(0, 255)
    return a


TRAIN_OPS = [gaussian_blur, motion_blur, low_res, jpeg, night, oblique,
             brightness_contrast, occlusion]

# Test alt kümeleri: (ad, fonksiyon, şiddet)
TEST_SUBSETS = {
    "blur": lambda a, r: motion_blur(gaussian_blur(a, r, 0.5), r, 0.7),
    "lowres": lambda a, r: low_res(a, r, 0.85),
    "night": lambda a, r: night(a, r, 0.8),
    "oblique": lambda a, r: oblique(a, r, 0.8),
    "jpeg": lambda a, r: jpeg(a, r, 0.9),
}


def random_degrade(img: Image.Image, rng: random.Random, p: float = 0.8,
                   max_ops: int = 3) -> Image.Image:
    """Eğitim için bozulma farkındalıklı veri artırma (rastgele doz)."""
    if rng.random() > p:
        return img
    a = _np(img)
    for op in rng.sample(TRAIN_OPS, rng.randint(1, max_ops)):
        a = op(a, rng, rng.uniform(0.1, 1.0))
    return Image.fromarray(a)


def apply_subset(img: Image.Image, name: str, rng: random.Random) -> Image.Image:
    return Image.fromarray(TEST_SUBSETS[name](_np(img), rng))
