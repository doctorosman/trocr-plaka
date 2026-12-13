"""Sentetik Türk plakası veri setlerini üretir.

data/synth/train      : eğitim yazı tipleri
data/synth/val        : eğitim yazı tipleri
data/synth/test_clean : eğitimde GÖRÜLMEYEN yazı tipleri, farklı plaka metinleri
data/synth/test_<b>   : test_clean'in aynı plakalarının bozulmuş sürümleri
                        (blur, lowres, night, oblique, jpeg) -> eşli karşılaştırma

Kullanım: python scripts/make_synth.py --n_train 20000 --n_val 1000 --n_test 1000
"""
import argparse
import csv
import os
import random
import sys
from multiprocessing import Pool

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from plaka.degrade import TEST_SUBSETS, apply_subset  # noqa: E402
from plaka.synth import TEST_FONTS, TRAIN_FONTS, make_sample, random_plate_text  # noqa: E402


def _job(args):
    out_dir, idx, seed, fonts, text = args
    rng = random.Random(seed)
    img, text = make_sample(rng, fonts, text=text)
    fn = f"{idx:06d}.png"
    img.save(os.path.join(out_dir, fn))
    return fn, text


def build(out_dir, n, seed, fonts, texts=None, workers=8):
    os.makedirs(out_dir, exist_ok=True)
    jobs = [(out_dir, i, seed * 1_000_003 + i, fonts, texts[i] if texts else None) for i in range(n)]
    with Pool(workers) as p:
        rows = p.map(_job, jobs, chunksize=64)
    with open(os.path.join(out_dir, "labels.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["filename", "text"])
        w.writerows(rows)
    return rows


def _deg_job(args):
    src, dst, name, seed = args
    from PIL import Image
    img = Image.open(src).convert("RGB")
    apply_subset(img, name, random.Random(seed)).save(dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synth")
    ap.add_argument("--n_train", type=int, default=20000)
    ap.add_argument("--n_val", type=int, default=1000)
    ap.add_argument("--n_test", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=max(1, os.cpu_count() - 1))
    a = ap.parse_args()

    # Eğitim ve test plaka metinleri kesişmesin (yakın kopya sızıntısını önler)
    rng = random.Random(12345)
    test_texts, seen = [], set()
    while len(test_texts) < a.n_test:
        t = random_plate_text(rng)
        if t not in seen:
            seen.add(t)
            test_texts.append(t)
    train_texts = []
    while len(train_texts) < a.n_train + a.n_val:
        t = random_plate_text(rng)
        if t not in seen:
            train_texts.append(t)

    print("train...")
    build(f"{a.out}/train", a.n_train, 1, TRAIN_FONTS, train_texts[: a.n_train], a.workers)
    print("val...")
    build(f"{a.out}/val", a.n_val, 2, TRAIN_FONTS, train_texts[a.n_train:], a.workers)
    print("test_clean...")
    rows = build(f"{a.out}/test_clean", a.n_test, 3, TEST_FONTS, test_texts, a.workers)
    for k, name in enumerate(TEST_SUBSETS):
        print(f"test_{name}...")
        d = f"{a.out}/test_{name}"
        os.makedirs(d, exist_ok=True)
        jobs = [(f"{a.out}/test_clean/{fn}", f"{d}/{fn}", name, 777 * (k + 1) + i)
                for i, (fn, _) in enumerate(rows)]
        with Pool(a.workers) as p:
            p.map(_deg_job, jobs, chunksize=64)
        with open(f"{d}/labels.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["filename", "text"])
            w.writerows(rows)
    print("tamam:", a.out)


if __name__ == "__main__":
    main()
