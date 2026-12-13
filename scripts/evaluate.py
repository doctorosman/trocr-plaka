"""Plaka test setlerinde değerlendirme + hız ölçümü.

python scripts/evaluate.py --ckpt checkpoints/A4_full --name A5_full_constrained --constrained
python scripts/evaluate.py --ckpt checkpoints/A4_full --name A6_full_int8 --constrained --int8 --max_items 300
"""
import argparse
import json
import os
import sys
import time

import torch
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from plaka.data import read_labels  # noqa: E402
from plaka.metrics import accuracy, bootstrap_ci, cer  # noqa: E402
from plaka.model import Recognizer, count_params, model_size_mb  # noqa: E402

SUBSETS = ["clean", "blur", "lowres", "night", "oblique", "jpeg"]


def speed(rec, imgs, n):
    imgs = imgs[:n]
    for im in imgs[:3]:
        rec([im])  # ısınma
    if rec.device == "cuda":
        torch.cuda.synchronize()
    t = time.perf_counter()
    for im in imgs:
        rec([im])
    if rec.device == "cuda":
        torch.cuda.synchronize()
    ms = 1000 * (time.perf_counter() - t) / len(imgs)
    return {"ms_per_plate": ms, "fps": 1000.0 / ms}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--data", default="data/synth")
    ap.add_argument("--subsets", default=",".join(SUBSETS))
    ap.add_argument("--constrained", action="store_true")
    ap.add_argument("--int8", action="store_true")
    ap.add_argument("--beams", type=int, default=5)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--max_items", type=int, default=None)
    ap.add_argument("--speed_n", type=int, default=50)
    ap.add_argument("--cpu_speed", action="store_true", help="CPU hızını da ölç")
    ap.add_argument("--out_results", default="results/plates")
    a = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() and not a.int8 else "cpu"
    rec = Recognizer(a.ckpt, device=device, int8=a.int8, num_beams=a.beams, constrained=a.constrained)
    out_dir = os.path.join(a.out_results, a.name)
    os.makedirs(out_dir, exist_ok=True)
    res = {"ckpt": a.ckpt, "constrained": a.constrained, "int8": a.int8, "beams": a.beams,
           "device": device, "cfg": rec.cfg, "subsets": {}}
    total, _ = count_params(rec.model)
    res["params_total"] = total
    res["size_mb"] = model_size_mb(rec.model)

    clean_imgs = None
    for s in a.subsets.split(","):
        root = os.path.join(a.data, f"test_{s}")
        if not os.path.isdir(root):
            print("atlanıyor (yok):", root)
            continue
        items = read_labels(root)[: a.max_items]
        preds, confs, refs = [], [], []
        imgs_cache = []
        for i in range(0, len(items), a.bs):
            batch = items[i:i + a.bs]
            imgs = [Image.open(p).convert("RGB") for p, _ in batch]
            if s == "clean" and len(imgs_cache) < a.speed_n:
                imgs_cache += imgs
            p, c = rec(imgs)
            preds += p
            confs += c
            refs += [t for _, t in batch]
        if s == "clean":
            clean_imgs = imgs_cache
        correct = [p == r for p, r in zip(preds, refs)]
        lo, hi = bootstrap_ci(correct)
        res["subsets"][s] = {"n": len(refs), "acc": accuracy(preds, refs), "cer": cer(preds, refs),
                             "acc_ci95": [lo, hi]}
        with open(os.path.join(out_dir, f"preds_{s}.jsonl"), "w", encoding="utf-8") as f:
            for (path, ref), p, c in zip(items, preds, confs):
                f.write(json.dumps({"file": os.path.basename(path), "ref": ref, "pred": p, "conf": c}) + "\n")
        print(f"[{a.name}] {s:8s} doğruluk {res['subsets'][s]['acc']:.2f}  CER {res['subsets'][s]['cer']:.2f}", flush=True)

    deg = [v["acc"] for k, v in res["subsets"].items() if k != "clean"]
    if deg and "clean" in res["subsets"]:
        res["degraded_mean_acc"] = sum(deg) / len(deg)
        res["robustness_drop"] = res["subsets"]["clean"]["acc"] - res["degraded_mean_acc"]

    if clean_imgs:
        res["speed"] = {device: speed(rec, clean_imgs, a.speed_n)}
        if a.cpu_speed and device == "cuda":
            rec.model.to("cpu")
            rec.device = "cpu"
            res["speed"]["cpu"] = speed(rec, clean_imgs, min(a.speed_n, 30))
        print(f"[{a.name}] hız: {res['speed']}")
    with open(os.path.join(out_dir, "eval.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
