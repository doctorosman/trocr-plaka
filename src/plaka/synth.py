"""Kural tabanlı sentetik Türk plakası üreticisi.

Plaka metni: il kodu (01-81) + 1-3 harf + 2-5 rakam (resmî kombinasyonlar).
Görüntü: beyaz zemin, siyah çerçeve, solda mavi 'TR' şeridi, verilen yazı tipi.
"""
from __future__ import annotations

import glob
import os
import random
from typing import List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .vocab import LETTERS, PLATE_PATTERNS, format_plate

FONT_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "fonts")
# Eğitimde görülen ve test için ayrılan (görülmeyen) yazı tipleri
TRAIN_FONTS = ["DejaVuSans-Bold.ttf", "DejaVuSansCondensed-Bold.ttf",
               "LiberationSans-Bold.ttf", "LiberationMono-Bold.ttf"]
TEST_FONTS = ["LiberationSansNarrow-Bold.ttf", "DejaVuSansMono-Bold.ttf"]


def random_plate_text(rng: random.Random) -> str:
    """Dengeli dağılımlı rastgele plaka metni (ezberlemeyi azaltmak için
    il kodu, harf sayısı ve harfler düzgün dağılımlı seçilir)."""
    il = rng.randint(1, 81)
    k = rng.choice([1, 2, 3])
    d = rng.choice(PLATE_PATTERNS[k])
    letters = "".join(rng.choice(LETTERS) for _ in range(k))
    digits = "".join(rng.choice("0123456789") for _ in range(d))
    if digits[0] == "0" and rng.random() < 0.7:  # gerçekte baştaki 0 seyrek
        digits = str(rng.randint(1, 9)) + digits[1:]
    return f"{il:02d}{letters}{digits}"


def _font(path: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path, size)


def render_plate(text: str, font_path: str, rng: random.Random,
                 width: int = 520, height: int = 112) -> Image.Image:
    """Düz (ön cepheden) plaka görüntüsü üretir."""
    bg = tuple(int(v) for v in np.clip(np.array([250, 250, 248]) - rng.randint(0, 35), 0, 255))
    img = Image.new("RGB", (width, height), bg)
    d = ImageDraw.Draw(img)
    # çerçeve
    bw = rng.randint(3, 6)
    d.rounded_rectangle([1, 1, width - 2, height - 2], radius=8, outline=(15, 15, 15), width=bw)
    # mavi TR şeridi
    strip_w = int(width * 0.085)
    blue = (rng.randint(0, 30), rng.randint(40, 80), rng.randint(140, 200))
    d.rectangle([bw, bw, strip_w, height - bw], fill=blue)
    tr_font = _font(os.path.join(FONT_DIR, "DejaVuSans-Bold.ttf"), int(height * 0.22))
    tw = d.textlength("TR", font=tr_font)
    d.text(((bw + strip_w - tw) / 2, height * 0.66), "TR", font=tr_font, fill=(255, 255, 255))
    # yıldız halkası (basit noktalar)
    cx, cy, r = (bw + strip_w) / 2, height * 0.33, height * 0.16
    for a in np.linspace(0, 2 * np.pi, 12, endpoint=False):
        x, y = cx + r * np.cos(a), cy + r * np.sin(a)
        d.ellipse([x - 1.6, y - 1.6, x + 1.6, y + 1.6], fill=(250, 220, 0))
    # metin
    s = format_plate(text)
    avail_w = width - strip_w - 30
    size = int(height * 0.78)
    font = _font(font_path, size)
    while d.textlength(s, font=font) > avail_w and size > 20:
        size -= 2
        font = _font(font_path, size)
    tw = d.textlength(s, font=font)
    bbox = d.textbbox((0, 0), s, font=font)
    th = bbox[3] - bbox[1]
    x = strip_w + 15 + (avail_w - tw) / 2 + rng.uniform(-4, 4)
    y = (height - th) / 2 - bbox[1] + rng.uniform(-3, 3)
    ink = rng.randint(0, 40)
    d.text((x, y), s, font=font, fill=(ink, ink, ink))
    return img


def place_in_scene(plate: Image.Image, rng: random.Random,
                   max_rot: float = 4.0, max_persp: float = 0.03) -> Image.Image:
    """Plakayı rastgele bir arka plana koyar, hafif döndürme/perspektif uygular
    ve tespit edicinin vereceği gibi gevşek bir kırpıntı döndürür."""
    p = np.array(plate)
    h, w = p.shape[:2]
    pad = int(0.25 * h)
    H, W = h + 2 * pad, w + 2 * pad
    base = np.array([rng.randint(20, 230) for _ in range(3)], dtype=np.float32)
    scene = np.clip(base + np.random.default_rng(rng.randint(0, 2**31)).normal(0, 18, (H, W, 3)), 0, 255).astype(np.uint8)
    scene = cv2.GaussianBlur(scene, (0, 0), 3)
    # perspektif + döndürme
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    j = lambda s: rng.uniform(-s, s)
    dst = np.float32([[pad + j(max_persp * w), pad + j(max_persp * h * 3)],
                      [pad + w + j(max_persp * w), pad + j(max_persp * h * 3)],
                      [pad + w + j(max_persp * w), pad + h + j(max_persp * h * 3)],
                      [pad + j(max_persp * w), pad + h + j(max_persp * h * 3)]])
    M = cv2.getPerspectiveTransform(src, dst)
    R = cv2.getRotationMatrix2D((W / 2, H / 2), rng.uniform(-max_rot, max_rot), 1.0)
    M = np.vstack([R, [0, 0, 1]]) @ M
    mask = cv2.warpPerspective(np.full((h, w), 255, np.uint8), M, (W, H))
    warped = cv2.warpPerspective(p, M, (W, H))
    scene[mask > 0] = warped[mask > 0]
    # gevşek kırpma (tespit kutusu gürültüsü)
    m = lambda: int(rng.uniform(0.02, 0.18) * h)
    x0, y0 = max(0, pad - m()), max(0, pad - m())
    x1, y1 = min(W, pad + w + m()), min(H, pad + h + m())
    return Image.fromarray(scene[y0:y1, x0:x1])


def make_sample(rng: random.Random, fonts: List[str], text: Optional[str] = None,
                **scene_kw) -> Tuple[Image.Image, str]:
    text = text or random_plate_text(rng)
    font = os.path.join(FONT_DIR, rng.choice(fonts))
    plate = render_plate(text, font, rng)
    return place_in_scene(plate, rng, **scene_kw), text
