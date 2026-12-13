"""Aşama 1 — Temel makalenin yeniden üretimi: IAM el yazısı test seti (CER).

Makale (Li vd., 2023, Tablo: IAM): TrOCR-Small 4.22, TrOCR-Base 3.42, TrOCR-Large 2.89 CER.
Kamuya açık ince ayarlı ağırlıklar Teklia/IAM-line test bölümünde değerlendirilir.
Ek olarak hafifletilmiş (INT8 dinamik nicemleme) model CPU'da aynı alt kümede ölçülür.

python scripts/reproduce_iam.py --models small,base --beams 10
"""
import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from plaka.metrics import cer  # noqa: E402
from plaka.model import model_size_mb, quantize_int8  # noqa: E402

PAPER = {"small": 4.22, "base": 3.42, "large": 2.89}
HF = {"small": "microsoft/trocr-small-handwritten", "base": "microsoft/trocr-base-handwritten",
      "large": "microsoft/trocr-large-handwritten"}


@torch.no_grad()
def run(model, proc, data, device, beams, bs, max_new=128, half=False):
    preds, refs, t_total = [], [], 0.0
    for i in range(0, len(data), bs):
        batch = data[i:i + bs]
        pv = proc(images=[b["image"].convert("RGB") for b in batch], return_tensors="pt").pixel_values.to(device)
        if half:
            pv = pv.half()
        if device == "cuda":
            torch.cuda.synchronize()
        t = time.perf_counter()
        out = model.generate(pv, num_beams=beams, max_new_tokens=max_new, early_stopping=True)
        if device == "cuda":
            torch.cuda.synchronize()
        t_total += time.perf_counter() - t
        preds += [s.strip() for s in proc.batch_decode(out, skip_special_tokens=True)]
        refs += [b["text"].strip() for b in batch]
        if (i // bs) % 20 == 0:
            print(f"  {i+len(batch)}/{len(data)}  ara CER {cer(preds, refs):.2f}", flush=True)
    return preds, refs, 1000 * t_total / len(data)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="small,base")
    ap.add_argument("--beams", type=int, default=10, help="makalede ışın genişliği 10")
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--max_samples", type=int, default=None)
    ap.add_argument("--int8_samples", type=int, default=200, help="CPU FP32/INT8 karşılaştırma alt kümesi")
    ap.add_argument("--out", default="results/repro_iam.json")
    a = ap.parse_args()

    from datasets import load_dataset
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel
    ds = load_dataset("Teklia/IAM-line", split="test")
    data = [ds[i] for i in range(len(ds) if a.max_samples is None else min(a.max_samples, len(ds)))]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    res = {"dataset": "Teklia/IAM-line test", "n": len(data), "beams": a.beams, "models": {}}

    for m in a.models.split(","):
        print(f"== TrOCR-{m} ({HF[m]})")
        proc = TrOCRProcessor.from_pretrained(HF[m])
        model = VisionEncoderDecoderModel.from_pretrained(HF[m]).to(device).eval()
        if device == "cuda":
            model.half()
        preds, refs, ms = run(model, proc, data, device, a.beams, a.bs, half=device == "cuda")
        res["models"][m] = {"paper_cer": PAPER[m], "cer": cer(preds, refs), "ms_per_line": ms,
                            "device": device, "params": sum(p.numel() for p in model.parameters()),
                            "examples": [{"ref": r, "pred": p} for p, r in list(zip(preds, refs))[:10]]}
        print(f"   CER {res['models'][m]['cer']:.2f} (makale {PAPER[m]})")

        if m == "small":  # hafifletilmiş sürüm: CPU FP32 vs INT8, aynı alt küme, ışın=1 (uç cihaz senaryosu)
            sub = data[: a.int8_samples]
            fp = VisionEncoderDecoderModel.from_pretrained(HF[m]).eval()
            p32, r32, ms32 = run(fp, proc, sub, "cpu", 1, 1)
            q = quantize_int8(VisionEncoderDecoderModel.from_pretrained(HF[m]))
            p8, r8, ms8 = run(q, proc, sub, "cpu", 1, 1)
            res["int8"] = {"model": m, "n": len(sub), "beams": 1,
                           "cer_fp32_cpu": cer(p32, r32), "cer_int8_cpu": cer(p8, r8),
                           "ms_fp32_cpu": ms32, "ms_int8_cpu": ms8,
                           "size_mb_fp32": model_size_mb(fp), "size_mb_int8": model_size_mb(q)}
            print("   INT8:", res["int8"])
        del model
        if device == "cuda":
            torch.cuda.empty_cache()

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    print("kaydedildi:", a.out)


if __name__ == "__main__":
    main()
