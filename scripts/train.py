"""TrOCR / TrOCR-Plaka eğitimi.

Örnekler:
  # Temel (makale yöntemi): BPE sözlük, kareye germe, artırma yok, tam ince ayar
  python scripts/train.py --run A0_baseline --vocab bpe --input stretch
  # Tam TrOCR-Plaka
  python scripts/train.py --run A4_full --vocab char --input pad --aug --lora
"""
import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from plaka.data import PlateDataset, collate  # noqa: E402
from plaka.metrics import accuracy, cer  # noqa: E402
from plaka.model import (apply_lora, convert_to_char_vocab, count_params,  # noqa: E402
                         load_pretrained, save_checkpoint)
from plaka.vocab import CharTokenizer, normalize  # noqa: E402


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


@torch.no_grad()
def quick_val(model, loader, tok, max_new, device, max_batches=10):
    model.eval()
    preds, refs = [], []
    for k, (pv, _, texts) in enumerate(loader):
        if k >= max_batches:
            break
        out = model.generate(pixel_values=pv.to(device), num_beams=1, max_new_tokens=max_new)
        preds += [normalize(t) for t in tok.batch_decode(out, skip_special_tokens=True)]
        refs += texts
    model.train()
    return accuracy(preds, refs), cer(preds, refs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--base", default="microsoft/trocr-small-printed")
    ap.add_argument("--data", default="data/synth")
    ap.add_argument("--vocab", choices=["bpe", "char"], default="char")
    ap.add_argument("--input", choices=["stretch", "pad"], default="pad")
    ap.add_argument("--aug", action="store_true", help="bozulma farkındalıklı veri artırma")
    ap.add_argument("--lora", action="store_true")
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=None, help="varsayılan: tam 5e-5, LoRA 5e-4")
    ap.add_argument("--eval_every", type=int, default=250)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max_train", type=int, default=None)
    ap.add_argument("--out_ckpt", default="checkpoints")
    ap.add_argument("--out_results", default="results/plates")
    a = ap.parse_args()

    set_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if a.base == "tiny":
        from plaka.tiny import build_tiny
        model, ip, bpe_tok = build_tiny()
    else:
        model, ip, bpe_tok = load_pretrained(a.base)

    if a.vocab == "char":
        tok = CharTokenizer()
        n_init = convert_to_char_vocab(model, bpe_tok, tok)
        print(f"karakter sözlüğü: {tok.vocab_size} belirteç, {n_init} tanesi BPE'den başlatıldı")
        max_new = 12
    else:
        tok, max_new = bpe_tok, 24

    if a.lora:
        model = apply_lora(model, a.vocab == "char", r=a.lora_r)
    total, trainable = count_params(model)
    print(f"parametre: toplam {total/1e6:.1f}M, eğitilen {trainable/1e6:.2f}M")
    model.to(device).train()

    train_ds = PlateDataset(f"{a.data}/train", ip, tok, a.vocab, a.input, augment=a.aug,
                            seed=a.seed, max_items=a.max_train)
    val_ds = PlateDataset(f"{a.data}/val", ip, tok, a.vocab, a.input, augment=False)
    tl = DataLoader(train_ds, batch_size=a.bs, shuffle=True, num_workers=a.workers,
                    collate_fn=collate, drop_last=True, persistent_workers=a.workers > 0)
    vl = DataLoader(val_ds, batch_size=a.bs, shuffle=False, num_workers=a.workers, collate_fn=collate)

    lr = a.lr or (5e-4 if a.lora else 5e-5)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    from transformers import get_linear_schedule_with_warmup
    sch = get_linear_schedule_with_warmup(opt, int(0.1 * a.steps), a.steps)
    use_amp = device == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    log = {"args": vars(a), "steps": [], "loss": [], "val_step": [], "val_acc": [], "val_cer": []}
    step, run_loss, n_loss, t0 = 0, 0.0, 0, time.time()
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    while step < a.steps:
        for pv, labels, _ in tl:
            pv, labels = pv.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                loss = model(pixel_values=pv, labels=labels).loss
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
            sch.step()
            step += 1
            run_loss += loss.item()
            n_loss += 1
            if step % 50 == 0 or step == a.steps:
                log["steps"].append(step)
                log["loss"].append(run_loss / n_loss)
                print(f"[{a.run}] adım {step}/{a.steps} kayıp {run_loss/n_loss:.4f} "
                      f"({time.time()-t0:.0f}s)", flush=True)
                run_loss, n_loss = 0.0, 0
            if step % a.eval_every == 0 or step == a.steps:
                acc, c = quick_val(model, vl, tok, max_new, device)
                log["val_step"].append(step)
                log["val_acc"].append(acc)
                log["val_cer"].append(c)
                print(f"[{a.run}] doğrulama: plaka doğruluğu {acc:.2f}  CER {c:.2f}", flush=True)
            if step >= a.steps:
                break
    train_time = time.time() - t0

    if a.lora:
        model = model.merge_and_unload()
    plaka_cfg = {"vocab": a.vocab, "input": a.input, "aug": a.aug, "lora": a.lora,
                 "base": a.base, "params_total": total, "params_trainable": trainable,
                 "train_time_s": train_time, "train_steps": a.steps, "seed": a.seed,
                 "peak_mem_gb": (torch.cuda.max_memory_allocated() / 2**30) if device == "cuda" else None}
    ck = os.path.join(a.out_ckpt, a.run)
    save_checkpoint(ck, model, ip, bpe_tok if a.vocab == "bpe" else None, plaka_cfg)
    os.makedirs(os.path.join(a.out_results, a.run), exist_ok=True)
    log.update(plaka_cfg)
    with open(os.path.join(a.out_results, a.run, "train_log.json"), "w", encoding="utf-8") as f:
        json.dump(log, f, indent=1)
    print(f"kaydedildi: {ck}  süre {train_time/60:.1f} dk")


if __name__ == "__main__":
    main()
