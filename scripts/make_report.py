"""Sonuçlardan tabloları, grafikleri, Word raporunu ve LaTeX tablo/makrolarını üretir.

Girdi : results/repro_iam.json, results/plates/<koşu>/{eval.json,train_log.json,preds_*.jsonl}
Çıktı : results/Deney_Raporu.docx, results/summary.md,
        paper/{tr,en}/{figures,tables}/, paper/{tr,en}/results_macros.tex
"""
import argparse
import glob
import json
import os
import statistics as st
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from plaka.metrics import accuracy, mcnemar  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--results", default="results")
ap.add_argument("--paper", default="paper")
ap.add_argument("--data", default="data/synth")
ap.add_argument("--github", default="https://github.com/KULLANICI/trocr-plaka")
ap.add_argument("--video", default="https://youtu.be/VIDEO_LINKI")
A = ap.parse_args()
R, P = A.results, A.paper
SUBS = ["blur", "lowres", "night", "oblique", "jpeg"]
ABL = ["A0_baseline", "A1_char", "A2_char_pad", "A3_aug", "A4_lora", "A5_constrained", "A6_int8"]
DESC = {
    "tr": {"A0_baseline": "Temel TrOCR (makale yöntemi: BPE, 384×384 germe, tam ince ayar)",
           "A1_char": "+ karakter düzeyinde plaka sözlüğü",
           "A2_char_pad": "+ en-boy oranını koruyan girdi",
           "A3_aug": "+ bozulma farkındalıklı veri artırma",
           "A4_lora": "+ LoRA (tam ince ayar yerine)",
           "A5_constrained": "+ format kısıtlı kod çözme (TrOCR-Plaka)",
           "A6_int8": "+ INT8 nicemleme (CPU, uç cihaz)"},
    "en": {"A0_baseline": "Baseline TrOCR (paper method: BPE, 384×384 resize, full fine-tuning)",
           "A1_char": "+ character-level plate vocabulary",
           "A2_char_pad": "+ aspect-ratio-preserving input",
           "A3_aug": "+ degradation-aware augmentation",
           "A4_lora": "+ LoRA (instead of full fine-tuning)",
           "A5_constrained": "+ format-constrained decoding (TrOCR-Plate)",
           "A6_int8": "+ INT8 quantization (CPU, edge)"},
}
SUBNAME = {"tr": {"clean": "Temiz", "blur": "Bulanık", "lowres": "Düşük çöz.", "night": "Gece",
                  "oblique": "Eğik", "jpeg": "JPEG"},
           "en": {"clean": "Clean", "blur": "Blur", "lowres": "Low-res", "night": "Night",
                  "oblique": "Oblique", "jpeg": "JPEG"}}
NA = "—"


def jload(p):
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return None


def preds(run, sub):
    p = f"{R}/plates/{run}/preds_{sub}.jsonl"
    if not os.path.exists(p):
        return []
    return [json.loads(l) for l in open(p, encoding="utf-8")]


EV = {r: jload(f"{R}/plates/{r}/eval.json") for r in ABL}
TL = {r: jload(f"{R}/plates/{r}/train_log.json") for r in ABL}
TL["A5_constrained"] = TL["A6_int8"] = TL["A4_lora"]
IAM = jload(f"{R}/repro_iam.json") or {}


def g(run, sub="clean", k="acc"):
    e = EV.get(run)
    try:
        return e["subsets"][sub][k]
    except (TypeError, KeyError):
        return None


def deg(run):
    return EV[run].get("degraded_mean_acc") if EV.get(run) else None


def drop(run):
    return EV[run].get("robustness_drop") if EV.get(run) else None


def cpu_ms(run):
    e = EV.get(run)
    if not e or "speed" not in e:
        return None
    return e["speed"].get("cpu", {}).get("ms_per_plate")


def gpu_ms(run):
    e = EV.get(run)
    if not e or "speed" not in e:
        return None
    return e["speed"].get("cuda", {}).get("ms_per_plate")


def f(x, d=2, sign=False):
    if x is None:
        return NA
    return (f"{x:+.{d}f}" if sign else f"{x:.{d}f}")


def seeds(prefix):
    """Ana karşılaştırma için tohum tekrarları (varsa) -> ort ± ss."""
    runs = [prefix] + sorted(os.path.basename(p) for p in glob.glob(f"{R}/plates/{prefix}_s*"))
    vals = {}
    for r in runs:
        e = jload(f"{R}/plates/{r}/eval.json")
        if e:
            vals.setdefault("clean", []).append(e["subsets"]["clean"]["acc"])
            if "degraded_mean_acc" in e:
                vals.setdefault("deg", []).append(e["degraded_mean_acc"])
    return vals


def ms(vals, k):
    v = vals.get(k, [])
    if len(v) >= 2:
        return f"{st.mean(v):.2f} ± {st.stdev(v):.2f}"
    return f(v[0]) if v else NA


S0, S5 = seeds("A0_baseline"), seeds("A5_constrained")
n_seeds = max(len(S0.get("clean", [])), 1)

# ------------------------------------------------------------- türetilmiş değerler
D = {}
D["base_clean"], D["full_clean"] = g("A0_baseline"), g("A5_constrained")
D["base_cer"], D["full_cer"] = g("A0_baseline", k="cer"), g("A5_constrained", k="cer")
D["base_deg"], D["full_deg"] = deg("A0_baseline"), deg("A5_constrained")
D["base_drop"], D["full_drop"] = drop("A0_baseline"), drop("A5_constrained")
D["gain_clean"] = (D["full_clean"] - D["base_clean"]) if None not in (D["full_clean"], D["base_clean"]) else None
D["gain_deg"] = (D["full_deg"] - D["base_deg"]) if None not in (D["full_deg"], D["base_deg"]) else None
D["drop_red"] = (100 * (D["base_drop"] - D["full_drop"]) / D["base_drop"]
                 if D["base_drop"] not in (None, 0) and D["full_drop"] is not None else None)
D["base_cpu"], D["full_cpu"], D["int8_cpu"] = cpu_ms("A0_baseline"), cpu_ms("A5_constrained"), cpu_ms("A6_int8")
D["base_gpu"], D["full_gpu"] = gpu_ms("A0_baseline"), gpu_ms("A5_constrained")
D["speedup"] = D["full_cpu"] / D["int8_cpu"] if D["full_cpu"] and D["int8_cpu"] else None

# INT8: aynı alt kümede FP32 (A5) doğruluğu
int8_pair = {}
if EV.get("A6_int8"):
    for s in ["clean"] + SUBS:
        p8, p32 = preds("A6_int8", s), preds("A5_constrained", s)
        n = len(p8)
        if n and len(p32) >= n:
            int8_pair[s] = (accuracy([x["pred"] for x in p32[:n]], [x["ref"] for x in p32[:n]]),
                            accuracy([x["pred"] for x in p8], [x["ref"] for x in p8]))
    if int8_pair:
        D["int8_fp32_all"] = st.mean(v[0] for v in int8_pair.values())
        D["int8_all"] = st.mean(v[1] for v in int8_pair.values())
        D["int8_loss"] = D["int8_fp32_all"] - D["int8_all"]
        D["int8_n"] = len(preds("A6_int8", "clean"))
D.setdefault("int8_loss", None)


def ptrain(run):
    t = TL.get(run)
    return t.get("params_trainable") if t else None


def ttime(run):
    t = TL.get(run)
    return t["train_time_s"] / 60 if t and t.get("train_time_s") else None


# McNemar: A0 vs A5 (temiz ve tüm bozulmuş alt kümeler birleşik)
MC = {}
for name, subs in (("clean", ["clean"]), ("degraded", SUBS)):
    ca, cb = [], []
    for s in subs:
        a, b = preds("A0_baseline", s), preds("A5_constrained", s)
        if a and b and len(a) == len(b):
            ca += [x["pred"] == x["ref"] for x in a]
            cb += [x["pred"] == x["ref"] for x in b]
    if ca:
        MC[name] = mcnemar(ca, cb)


def pfmt(p):
    if p is None:
        return NA
    return "< 0,001" if p < 1e-3 else f"{p:.3f}"


# Hipotezler
def verdict(ok, lang):
    if ok is None:
        return {"tr": "test edilemedi", "en": "not tested"}[lang]
    return {"tr": ("desteklendi" if ok else "desteklenmedi"), "en": ("supported" if ok else "not supported")}[lang]


H = {
    "H1": (D["gain_clean"] >= 3.0) if D["gain_clean"] is not None else None,
    "H2": (D["drop_red"] >= 30.0) if D["drop_red"] is not None else None,
    "H3": None,
    "H4": ((D["int8_loss"] <= 1.0 and (D["speedup"] or 0) >= 2.0)
           if D["int8_loss"] is not None and D["speedup"] else None),
}

im = IAM.get("models", {})
i8 = IAM.get("int8", {})

# ------------------------------------------------------------- tablolar (ortak satırlar)
def comparison_rows(lang):
    T = {"tr": {"iam_s": "IAM CER (%) ↓, TrOCR-Small", "iam_b": "IAM CER (%) ↓, TrOCR-Base",
                "iam8": f"IAM CER (%) ↓, Small, CPU, {i8.get('n', '?')} satır, ışın=1",
                "iam8ms": "IAM ms/satır ↓, CPU", "iam8mb": "Model boyutu (MB) ↓",
                "acc": "Plaka doğruluğu (%) ↑, temiz", "cer": "Plaka CER (%) ↓, temiz",
                "deg": "Plaka doğruluğu (%) ↑, bozulmuş ort.", "drop": "Dayanıklılık düşüşü (puan) ↓",
                "cpu": "CPU ms/plaka ↓ (INT8: son sütunda parantez içinde)", "gpu": "GPU ms/plaka ↓",
                "par": "Eğitilen parametre (M) ↓", "na": "makalede yok"},
         "en": {"iam_s": "IAM CER (%) ↓, TrOCR-Small", "iam_b": "IAM CER (%) ↓, TrOCR-Base",
                "iam8": f"IAM CER (%) ↓, Small, CPU, {i8.get('n', '?')} lines, beam=1",
                "iam8ms": "IAM ms/line ↓, CPU", "iam8mb": "Model size (MB) ↓",
                "acc": "Plate accuracy (%) ↑, clean", "cer": "Plate CER (%) ↓, clean",
                "deg": "Plate accuracy (%) ↑, degraded mean", "drop": "Robustness drop (points) ↓",
                "cpu": "CPU ms/plate ↓ (INT8 in parentheses)", "gpu": "GPU ms/plate ↓",
                "par": "Trainable parameters (M) ↓", "na": "not reported"}}[lang]
    p0, p5 = ptrain("A0_baseline"), ptrain("A4_lora")
    full_cpu = f(D["full_cpu"], 1) + (f" ({f(D['int8_cpu'], 1)})" if D["int8_cpu"] else "")
    return [
        [T["iam_s"], "4.22", f(im.get("small", {}).get("cer")), NA],
        [T["iam_b"], "3.42", f(im.get("base", {}).get("cer")), NA],
        [T["iam8"], NA, f(i8.get("cer_fp32_cpu")), f(i8.get("cer_int8_cpu"))],
        [T["iam8ms"], NA, f(i8.get("ms_fp32_cpu"), 1), f(i8.get("ms_int8_cpu"), 1)],
        [T["iam8mb"], NA, f(i8.get("size_mb_fp32"), 0), f(i8.get("size_mb_int8"), 0)],
        [T["acc"], T["na"], ms(S0, "clean"), ms(S5, "clean")],
        [T["cer"], T["na"], f(D["base_cer"]), f(D["full_cer"])],
        [T["deg"], T["na"], ms(S0, "deg"), ms(S5, "deg")],
        [T["drop"], T["na"], f(D["base_drop"]), f(D["full_drop"])],
        [T["cpu"], T["na"], f(D["base_cpu"], 1), full_cpu],
        [T["gpu"], T["na"], f(D["base_gpu"], 1), f(D["full_gpu"], 1)],
        [T["par"], T["na"], f(p0 / 1e6 if p0 else None), f(p5 / 1e6 if p5 else None)],
    ]


COMP_HDR = {"tr": ["Ölçüt", "Makalenin sonucu", "Bizim tekrarladığımız sonuç", "Geliştirilmiş yöntemin sonucu"],
            "en": ["Metric", "Paper result", "Our reproduction", "Improved method"]}


def ablation_rows(lang):
    rows, prev = [], None
    for r in ABL:
        if not EV.get(r):
            continue
        c, d_ = g(r), deg(r)
        note = ""
        if r == "A6_int8" and int8_pair:
            c = int8_pair["clean"][1]
            d_ = st.mean(v[1] for k, v in int8_pair.items() if k != "clean") if len(int8_pair) > 1 else None
            ref_c = int8_pair["clean"][0]
            ref_d = st.mean(v[0] for k, v in int8_pair.items() if k != "clean") if len(int8_pair) > 1 else None
            dc = c - ref_c
            dd = (d_ - ref_d) if d_ is not None and ref_d is not None else None
            note = "*"
        else:
            dc = (c - prev[0]) if prev and c is not None and prev[0] is not None else None
            dd = (d_ - prev[1]) if prev and d_ is not None and prev[1] is not None else None
        p = ptrain(r)
        rows.append([r.split("_")[0], DESC[lang][r] + note, f(c), f(g(r, k="cer")) if r != "A6_int8" else NA,
                     f(d_), f(drop(r)) if r != "A6_int8" else NA, f(dc, sign=True), f(dd, sign=True),
                     f(p / 1e6 if p else None), f(ttime(r), 1)])
        if r != "A6_int8":
            prev = (c, d_)
    return rows


ABL_HDR = {"tr": ["#", "Yapılandırma", "Doğr. temiz", "CER", "Doğr. bozulmuş", "Düşüş", "Δ temiz", "Δ bozulmuş",
                  "Eğit. par. (M)", "Süre (dk)"],
           "en": ["#", "Configuration", "Acc. clean", "CER", "Acc. degraded", "Drop", "Δ clean", "Δ degraded",
                  "Train. par. (M)", "Time (min)"]}


def robustness_rows(lang):
    rows = []
    for r in ABL[:6]:
        if EV.get(r):
            rows.append([r.split("_")[0]] + [f(g(r, s)) for s in ["clean"] + SUBS])
    return rows


ROB_HDR = {l: ["#"] + [SUBNAME[l][s] for s in ["clean"] + SUBS] for l in ("tr", "en")}

# ------------------------------------------------------------- LaTeX
for _L in ("tr", "en"):
    os.makedirs(f"{P}/{_L}/tables", exist_ok=True)


def tex_escape(s):
    return (str(s).replace("%", r"\%").replace("±", r"$\pm$").replace("↑", r"$\uparrow$")
            .replace("↓", r"$\downarrow$").replace("×", r"$\times$").replace("Δ", r"$\Delta$")
            .replace("#", r"\#").replace("_", r"\_").replace("—", "--"))


def write_tex(name, hdr, rows, cols, size=r"\footnotesize"):
    with open(f"{P}/{name[:2]}/tables/{name[3:]}.tex", "w", encoding="utf-8") as fh:
        fh.write(size + "\n" + r"\begin{tabular}{" + cols + "}\n\\toprule\n")
        fh.write(" & ".join(r"\textbf{" + tex_escape(h) + "}" for h in hdr) + r" \\" + "\n\\midrule\n")
        for r in rows:
            fh.write(" & ".join(tex_escape(c) for c in r) + r" \\" + "\n")
        fh.write("\\bottomrule\n\\end{tabular}\n")


for L in ("tr", "en"):
    write_tex(f"{L}_comparison", COMP_HDR[L], comparison_rows(L),
              r"p{4.7cm}>{\centering\arraybackslash}p{2.1cm}>{\centering\arraybackslash}p{2.7cm}>{\centering\arraybackslash}p{2.7cm}")
    write_tex(f"{L}_ablation", ABL_HDR[L], ablation_rows(L), "lp{3.8cm}cccccccc", r"\scriptsize")
    write_tex(f"{L}_robustness", ROB_HDR[L], robustness_rows(L), "lcccccc")

# makrolar
def m(x, d=2):
    return f(x, d) if x is not None else "--"


macros = {
    "IAMSmallOurs": m(im.get("small", {}).get("cer")), "IAMBaseOurs": m(im.get("base", {}).get("cer")),
    "IAMSmallDiff": m((im["small"]["cer"] - 4.22) if "small" in im else None),
    "IAMBaseDiff": m((im["base"]["cer"] - 3.42) if "base" in im else None),
    "IAMN": str(IAM.get("n", "--")), "IAMBeams": str(IAM.get("beams", "--")),
    "IAMIntFP": m(i8.get("cer_fp32_cpu")), "IAMIntEight": m(i8.get("cer_int8_cpu")),
    "IAMIntSpeedup": m(i8["ms_fp32_cpu"] / i8["ms_int8_cpu"] if i8.get("ms_int8_cpu") else None),
    "IAMIntSizeFP": m(i8.get("size_mb_fp32"), 0), "IAMIntSizeEight": m(i8.get("size_mb_int8"), 0),
    "BaseClean": m(D["base_clean"]), "FullClean": m(D["full_clean"]),
    "BaseCER": m(D["base_cer"]), "FullCER": m(D["full_cer"]),
    "BaseDeg": m(D["base_deg"]), "FullDeg": m(D["full_deg"]),
    "BaseDrop": m(D["base_drop"]), "FullDrop": m(D["full_drop"]),
    "GainClean": m(D["gain_clean"]), "GainDeg": m(D["gain_deg"]), "DropRed": m(D["drop_red"], 1),
    "BaseCPU": m(D["base_cpu"], 1), "FullCPU": m(D["full_cpu"], 1), "IntEightCPU": m(D["int8_cpu"], 1),
    "SpeedUp": m(D["speedup"]), "IntEightLoss": m(D["int8_loss"]),
    "IntEightN": str(D.get("int8_n", "--")),
    "McNemarCleanP": pfmt(MC.get("clean", {}).get("p")), "McNemarDegP": pfmt(MC.get("degraded", {}).get("p")),
    "TrainBase": m((ptrain("A0_baseline") or 0) / 1e6 or None), "TrainFull": m((ptrain("A4_lora") or 0) / 1e6 or None),
    "NSeeds": str(n_seeds), "Steps": str((TL.get("A0_baseline") or {}).get("train_steps", (TL.get("A0_baseline") or {}).get("steps", "--"))),
}
for k, (a, b) in {"CharGain": ("A1_char", "A0_baseline"), "PadGain": ("A2_char_pad", "A1_char"),
                  "LoraDelta": ("A4_lora", "A3_aug"), "ConstrGain": ("A5_constrained", "A4_lora")}.items():
    macros[k] = m(g(a) - g(b) if g(a) is not None and g(b) is not None else None)
    macros[k + "Deg"] = m(deg(a) - deg(b) if deg(a) is not None and deg(b) is not None else None)
macros["AugGainDeg"] = m(deg("A3_aug") - deg("A2_char_pad") if deg("A3_aug") is not None and deg("A2_char_pad") is not None else None)
macros["AugGain"] = m(g("A3_aug") - g("A2_char_pad") if g("A3_aug") is not None and g("A2_char_pad") is not None else None)
for h in H:
    macros[f"{h}TR".replace("1", "One").replace("2", "Two").replace("3", "Three").replace("4", "Four")] = verdict(H[h], "tr")
    macros[f"{h}EN".replace("1", "One").replace("2", "Two").replace("3", "Three").replace("4", "Four")] = verdict(H[h], "en")
for _L in ("tr", "en"):
    with open(f"{P}/{_L}/results_macros.tex", "w", encoding="utf-8") as fh:
        fh.write("% make_report.py tarafından otomatik üretildi — elle düzenlemeyin\n")
        for k, v in macros.items():
            fh.write(f"\\newcommand{{\\{k}}}{{{tex_escape(v)}}}\n")
        fh.write(f"\\newcommand{{\\GitHubURL}}{{\\url{{{A.github}}}}}\n")

# ------------------------------------------------------------- grafikler
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 150, "savefig.bbox": "tight"})
C0, C5, CG = "#8a8f98", "#1f5fbf", "#d9822b"
LBL = {"tr": {"base": "Temel TrOCR", "full": "TrOCR-Plaka", "step": "Eğitim adımı", "loss": "Eğitim kaybı",
              "vacc": "Doğrulama plaka doğruluğu (%)", "acc": "Plaka doğruluğu (%)", "cov": "Kapsama (%)",
              "prec": "Kesinlik (%)", "true": "Gerçek karakter", "pred": "Tahmin edilen karakter",
              "ms": "CPU gecikmesi (ms/plaka, log)", "clean": "Temiz", "deg": "Bozulmuş ort.",
              "paper": "Makale", "ours": "Tekrarımız", "cer": "IAM CER (%)", "int8": "TrOCR-Plaka INT8"},
       "en": {"base": "Baseline TrOCR", "full": "TrOCR-Plate", "step": "Training step", "loss": "Training loss",
              "vacc": "Validation plate accuracy (%)", "acc": "Plate accuracy (%)", "cov": "Coverage (%)",
              "prec": "Precision (%)", "true": "True character", "pred": "Predicted character",
              "ms": "CPU latency (ms/plate, log)", "clean": "Clean", "deg": "Degraded mean",
              "paper": "Paper", "ours": "Ours", "cer": "IAM CER (%)", "int8": "TrOCR-Plate INT8"}}


def save(fig, L, name):
    d = f"{P}/{L}/figures"
    os.makedirs(d, exist_ok=True)
    fig.savefig(f"{d}/{name}.pdf")
    fig.savefig(f"{d}/{name}.png", dpi=200)
    plt.close(fig)


def fig_samples(L):
    from PIL import Image
    subs = ["clean"] + SUBS
    paths = [(s, f"{A.data}/test_{s}/{i:06d}.png") for i in range(3) for s in subs]
    if not all(os.path.exists(p) for _, p in paths):
        return
    fig, ax = plt.subplots(3, 6, figsize=(10, 1.9))
    for k, (s, p) in enumerate(paths):
        a = ax[k // 6][k % 6]
        a.imshow(Image.open(p))
        a.axis("off")
        if k < 6:
            a.set_title(SUBNAME[L][s], fontsize=8)
    save(fig, L, "fig1_samples")


def fig_curves(L):
    fig1, a1 = plt.subplots(figsize=(4.2, 2.8))
    fig2, a2 = plt.subplots(figsize=(4.2, 2.8))
    any_ = False
    cmap = plt.get_cmap("viridis")
    runs = [r for r in ABL[:5] if TL.get(r)]
    for i, r in enumerate(runs):
        t = TL[r]
        if not isinstance(t["steps"], list):  # v1 train.py kayıtları: adım listesi ezilmişti
            n = len(t["loss"])
            t["train_steps"] = t["steps"]
            t["steps"] = [min(50 * (i + 1), t["train_steps"]) for i in range(n)]
        col = C0 if r == "A0_baseline" else (C5 if r == "A4_lora" else cmap(0.25 + 0.15 * i))
        a1.plot(t["steps"], t["loss"], label=r.split("_")[0], color=col, lw=1.2)
        a2.plot(t["val_step"], t["val_acc"], marker="o", ms=2.5, label=r.split("_")[0], color=col, lw=1.2)
        any_ = True
    if not any_:
        return
    a1.set_yscale("log")
    a1.set(xlabel=LBL[L]["step"], ylabel=LBL[L]["loss"])
    a2.set(xlabel=LBL[L]["step"], ylabel=LBL[L]["vacc"])
    a1.legend(frameon=False, fontsize=7)
    a2.legend(frameon=False, fontsize=7)
    save(fig1, L, "fig2_loss")
    save(fig2, L, "fig3_valacc")


def fig_confusion(L):
    from plaka.vocab import PLATE_CHARS
    pairs = []
    for s in ["clean"] + SUBS:
        for x in preds("A5_constrained", s):
            if len(x["pred"]) == len(x["ref"]):
                pairs += [(a, b) for a, b in zip(x["ref"], x["pred"]) if a != b]
    if not pairs:
        return
    idx = {c: i for i, c in enumerate(PLATE_CHARS)}
    M = np.zeros((len(PLATE_CHARS), len(PLATE_CHARS)))
    for a, b in pairs:
        if a in idx and b in idx:
            M[idx[a], idx[b]] += 1
    keep = np.where(M.sum(0) + M.sum(1) > 0)[0]
    M = M[np.ix_(keep, keep)]
    labels = [PLATE_CHARS[i] for i in keep]
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    im_ = ax.imshow(M, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels, fontsize=6)
    ax.set_yticks(range(len(labels)), labels, fontsize=6)
    ax.set(xlabel=LBL[L]["pred"], ylabel=LBL[L]["true"])
    fig.colorbar(im_, ax=ax, shrink=0.7)
    save(fig, L, "fig4_confusion")


def fig_coverage(L):
    fig, ax = plt.subplots(figsize=(4.2, 2.8))
    ok = False
    for r, col, lab in (("A0_baseline", C0, LBL[L]["base"]), ("A5_constrained", C5, LBL[L]["full"])):
        xs = sum((preds(r, s) for s in ["clean"] + SUBS), [])
        if not xs:
            continue
        xs.sort(key=lambda x: -x["conf"])
        corr = np.cumsum([x["pred"] == x["ref"] for x in xs])
        n = np.arange(1, len(xs) + 1)
        ax.plot(100 * n / len(xs), 100 * corr / n, color=col, label=lab)
        ok = True
    if ok:
        ax.set(xlabel=LBL[L]["cov"], ylabel=LBL[L]["prec"])
        ax.legend(frameon=False)
        save(fig, L, "fig5_coverage")
    else:
        plt.close(fig)


def fig_comparison(L):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw={"width_ratios": [1, 1.2]})
    ms_ = [m_ for m_ in ("small", "base") if m_ in im]
    if ms_:
        x = np.arange(len(ms_))
        a1.bar(x - 0.18, [im[m_]["paper_cer"] for m_ in ms_], 0.36, color=C0, label=LBL[L]["paper"])
        a1.bar(x + 0.18, [im[m_]["cer"] for m_ in ms_], 0.36, color=C5, label=LBL[L]["ours"])
        a1.set_xticks(x, [f"TrOCR-{m_.capitalize()}" for m_ in ms_])
        a1.set_ylabel(LBL[L]["cer"])
        a1.legend(frameon=False, fontsize=7)
    x = np.arange(2)
    if D["base_clean"] is not None and D["full_clean"] is not None:
        b0 = [D["base_clean"], D["base_deg"] or 0]
        b5 = [D["full_clean"], D["full_deg"] or 0]
        a2.bar(x - 0.18, b0, 0.36, color=C0, label=LBL[L]["base"])
        a2.bar(x + 0.18, b5, 0.36, color=C5, label=LBL[L]["full"])
        for xi, v in zip(x, b0):
            a2.text(xi - 0.18, v + 1, f"{v:.1f}", ha="center", fontsize=7)
        for xi, v in zip(x, b5):
            a2.text(xi + 0.18, v + 1, f"{v:.1f}", ha="center", fontsize=7)
        a2.set_xticks(x, [LBL[L]["clean"], LBL[L]["deg"]])
        a2.set_ylabel(LBL[L]["acc"])
        a2.set_ylim(0, 105)
        a2.legend(frameon=False, fontsize=7, loc="lower left")
    save(fig, L, "fig6_comparison")


def fig_ablation(L):
    runs = [r for r in ABL[:6] if EV.get(r)]
    if not runs:
        return
    fig, ax = plt.subplots(figsize=(7.2, 2.7))
    x = np.arange(len(runs))
    ax.bar(x - 0.18, [g(r) or 0 for r in runs], 0.36, color=C5, label=LBL[L]["clean"])
    ax.bar(x + 0.18, [deg(r) or 0 for r in runs], 0.36, color=CG, label=LBL[L]["deg"])
    ax.set_xticks(x, [r.split("_")[0] for r in runs])
    ax.set_ylabel(LBL[L]["acc"])
    ax.set_ylim(0, 105)
    ax.legend(frameon=False, fontsize=7, ncol=2)
    save(fig, L, "fig7_ablation")


def fig_speed(L):
    pts = []
    for r, lab, col in (("A0_baseline", LBL[L]["base"], C0), ("A5_constrained", LBL[L]["full"], C5)):
        if cpu_ms(r) and g(r) is not None:
            pts.append((cpu_ms(r), g(r), lab, col))
    if D["int8_cpu"] and int8_pair:
        pts.append((D["int8_cpu"], int8_pair["clean"][1], LBL[L]["int8"], CG))
    if not pts:
        return
    fig, ax = plt.subplots(figsize=(4.2, 2.8))
    for x_, y_, lab, col in pts:
        ax.scatter(x_, y_, s=45, color=col, label=lab, zorder=3)
    ax.set_xscale("log")
    ax.set(xlabel=LBL[L]["ms"], ylabel=LBL[L]["acc"] + f" ({LBL[L]['clean'].lower()})")
    ax.legend(frameon=False, fontsize=7)
    save(fig, L, "fig8_speed_accuracy")


def fig_robust(L):
    if not EV.get("A0_baseline") or not EV.get("A5_constrained"):
        return
    subs = ["clean"] + SUBS
    x = np.arange(len(subs))
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    ax.bar(x - 0.18, [g("A0_baseline", s) or 0 for s in subs], 0.36, color=C0, label=LBL[L]["base"])
    ax.bar(x + 0.18, [g("A5_constrained", s) or 0 for s in subs], 0.36, color=C5, label=LBL[L]["full"])
    ax.set_xticks(x, [SUBNAME[L][s] for s in subs])
    ax.set_ylabel(LBL[L]["acc"])
    ax.set_ylim(0, 105)
    ax.legend(frameon=False, fontsize=7, ncol=2)
    save(fig, L, "fig9_robustness")


for L in ("tr", "en"):
    for fn in (fig_samples, fig_curves, fig_confusion, fig_coverage, fig_comparison, fig_ablation,
               fig_speed, fig_robust):
        try:
            fn(L)
        except Exception as e:  # tek bir grafik hatası raporu durdurmasın
            print(f"uyarı: {fn.__name__}({L}) üretilemedi: {e}")

# ------------------------------------------------------------- yorum metni (TR)
def comment_tr():
    s = []
    if im:
        parts = [f"TrOCR-{k.capitalize()} için IAM test setinde CER {f(v['cer'])} (makale {v['paper_cer']})"
                 for k, v in im.items()]
        s.append("Yeniden üretim: " + "; ".join(parts) + ". Farklar; Teklia/IAM-line bölmesinin makaledeki "
                 "bölmeden farklı olabilmesi, fp16 çıkarım ve metin normalizasyonu (boşluk, noktalama) "
                 "farklarıyla açıklanabilir.")
    if i8:
        s.append(f"Hafifletme: INT8 dinamik nicemleme, model boyutunu {f(i8.get('size_mb_fp32'), 0)} MB'tan "
                 f"{f(i8.get('size_mb_int8'), 0)} MB'a indirdi; CPU gecikmesi {f(i8.get('ms_fp32_cpu'), 0)} → "
                 f"{f(i8.get('ms_int8_cpu'), 0)} ms/satır, CER {f(i8.get('cer_fp32_cpu'))} → {f(i8.get('cer_int8_cpu'))} oldu.")
    if D["gain_clean"] is not None:
        yon = "artırdı" if D["gain_clean"] > 0 else "azalttı"
        s.append(f"Plaka tanıma: TrOCR-Plaka, temel TrOCR'a göre temiz test setinde plaka doğruluğunu "
                 f"{f(D['base_clean'])}%'den {f(D['full_clean'])}%'ye ({f(D['gain_clean'], sign=True)} puan) {yon}; "
                 f"bozulmuş alt kümelerin ortalamasında {f(D['base_deg'])}% → {f(D['full_deg'])}% "
                 f"({f(D['gain_deg'], sign=True)} puan) oldu. McNemar testi p (temiz) = {pfmt(MC.get('clean', {}).get('p'))}, "
                 f"p (bozulmuş) = {pfmt(MC.get('degraded', {}).get('p'))}.")
    if D["drop_red"] is not None:
        s.append(f"Temizden bozulmuşa doğruluk düşüşü {f(D['base_drop'])} puandan {f(D['full_drop'])} puana "
                 f"indi (göreli {f(D['drop_red'], 1)}% azalma).")
    steps = [(r, g(r), deg(r)) for r in ABL[:6] if EV.get(r)]
    if len(steps) > 1:
        deltas = [(steps[i][0], (steps[i][1] or 0) - (steps[i - 1][1] or 0), (steps[i][2] or 0) - (steps[i - 1][2] or 0))
                  for i in range(1, len(steps))]
        best_c = max(deltas, key=lambda d: d[1])
        best_d = max(deltas, key=lambda d: d[2])
        s.append(f"Ablation: temiz doğruluğa en büyük katkıyı '{DESC['tr'][best_c[0]]}' ({f(best_c[1], sign=True)} puan), "
                 f"bozulmuş doğruluğa en büyük katkıyı '{DESC['tr'][best_d[0]]}' ({f(best_d[2], sign=True)} puan) sağladı.")
    if D["int8_loss"] is not None:
        s.append(f"Uç cihaz: INT8 model, aynı {D.get('int8_n')} örneklik alt kümelerde FP32'ye göre "
                 f"{f(D['int8_loss'])} puan doğruluk kaybıyla CPU'da {f(D['speedup'])} kat hızlandı.")
    s.append("Hipotezler: " + ", ".join(f"{h} {verdict(v, 'tr')}" for h, v in H.items())
             + " (H3 gerçek plaka verisi gerektirdiği için bu aşamada test edilmedi).")
    s.append("Sınırlılık: Plaka sonuçları sentetik test setinden (eğitimde görülmeyen yazı tipleri ve plaka "
             "metinleri) elde edilmiştir; bozulma türleri eğitim artırmasıyla aynı ailedendir. Gerçek saha "
             "verisiyle doğrulama sonraki adımdır.")
    return s


COMMENT = comment_tr()

# ------------------------------------------------------------- Word raporu
def docx_report():
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Cm, Pt, RGBColor
    doc = Document()
    sty = doc.styles["Normal"]
    sty.font.name, sty.font.size = "Calibri", Pt(10.5)
    for s in doc.sections:
        s.left_margin = s.right_margin = Cm(2.0)
        s.top_margin = s.bottom_margin = Cm(2.0)
    h = doc.add_heading("Görüntü İşleme – Ödev 2: Deney Raporu", 0)
    doc.add_paragraph("TrOCR-Plaka: Akıllı şehir ulaşım sistemleri için bozulmaya dayanıklı ve hafif Türk plakası tanıma")
    doc.add_paragraph("Osman Yasir İNAN, Kerim Batuhan ATEŞTEPE · Danışman: Dr. Öğr. Üyesi Emin GÜNEY · "
                      "Sakarya Uygulamalı Bilimler Üniversitesi")
    p = doc.add_paragraph()
    p.add_run("GitHub: ").bold = True
    p.add_run(A.github + "    ")
    p.add_run("Demo videosu: ").bold = True
    p.add_run(A.video)

    def table(hdr, rows, widths=None, font=9):
        t = doc.add_table(rows=1, cols=len(hdr))
        t.style = "Light Grid Accent 1"
        t.autofit = False
        for i, x in enumerate(hdr):
            c = t.rows[0].cells[i]
            c.text = ""
            r = c.paragraphs[0].add_run(str(x))
            r.bold, r.font.size = True, Pt(font)
        for row in rows:
            cells = t.add_row().cells
            for i, x in enumerate(row):
                cells[i].text = ""
                cells[i].paragraphs[0].add_run(str(x)).font.size = Pt(font)
        if widths:
            for row in t.rows:
                for i, w in enumerate(widths):
                    row.cells[i].width = Cm(w)
        return t

    def figure(name, cap, w=15):
        pth = f"{P}/tr/figures/{name}.png"
        if os.path.exists(pth):
            doc.add_picture(pth, width=Cm(w))
            doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
            c = doc.add_paragraph(cap)
            c.alignment = WD_ALIGN_PARAGRAPH.CENTER
            c.runs[0].italic = True
            c.runs[0].font.size = Pt(9)

    doc.add_heading("1. Deney düzeni (özet)", 1)
    for b in [
        "Tekrarlama: Kamuya açık ince ayarlı TrOCR ağırlıkları (microsoft/trocr-small-handwritten, "
        f"trocr-base-handwritten) IAM satır düzeyi test setinde ({IAM.get('n', '?')} satır, ışın genişliği "
        f"{IAM.get('beams', '?')}) değerlendirildi; ölçüt CER (makaledeki ölçüt).",
        "Geliştirme (TrOCR-Plaka): trocr-small-printed üzerine (1) karakter düzeyinde plaka sözlüğü, "
        "(2) en-boy oranını koruyan girdi, (3) bozulma farkındalıklı veri artırma, (4) LoRA ile parametre-verimli "
        "ince ayar, (5) Türk plaka formatına kısıtlı ışın araması ve (6) INT8 nicemleme eklendi.",
        "Veri: Kural tabanlı sentetik Türk plakaları (eğitim "
        f"{len(open(f'{A.data}/train/labels.csv').readlines()) - 1 if os.path.exists(f'{A.data}/train/labels.csv') else '?'} görüntü). "
        "Test seti eğitimde görülmeyen yazı tipleri ve plaka metinleriyle üretildi; aynı plakaların bulanık, "
        "düşük çözünürlüklü, gece, eğik ve JPEG sıkıştırmalı eşli alt kümeleri türetildi.",
        f"Eğitim: her yapılandırma {macros['Steps']} adım, toplu iş 32, AdamW, doğrusal ısınma/azalma, fp16; "
        f"ana karşılaştırma {n_seeds} tohumla.",
        "Ölçütler: plaka düzeyinde tam eşleşme doğruluğu, karakter hata oranı (CER), bozulmuş alt küme doğruluğu, "
        "dayanıklılık düşüşü (temiz − bozulmuş ort.), ms/plaka, eğitilen parametre sayısı.",
    ]:
        doc.add_paragraph(b, style="List Bullet")

    doc.add_heading("2. Karşılaştırma tablosu", 1)
    doc.add_paragraph("Tablo 1. Makalenin sonucu, bizim tekrarımız ve geliştirilmiş yöntem (aynı başarı ölçütleriyle). "
                      "IAM satırlarında geliştirilmiş yöntem hafifletilmiş (INT8) TrOCR'dır; plaka satırlarında "
                      "'tekrar' sütunu makale yönteminin plakaya doğrudan uygulanmasıdır (makalede plaka sonucu yoktur).")
    table(COMP_HDR["tr"], comparison_rows("tr"), [6.5, 3, 3.5, 3.5])
    figure("fig6_comparison", "Şekil 1. Solda IAM CER (makale ve tekrarımız), sağda plaka doğruluğu (temel ve TrOCR-Plaka).")

    doc.add_heading("3. Ablation sonuçları", 1)
    doc.add_paragraph("Tablo 2. Bileşenler sırayla eklenmiştir; Δ sütunları bir önceki satıra göre değişimdir. "
                      f"(*) INT8 satırı CPU'da {D.get('int8_n', '?')}'er örneklik alt kümelerde ölçülmüş, Δ değerleri aynı alt kümelerdeki "
                      "FP32 TrOCR-Plaka'ya göredir.")
    table(ABL_HDR["tr"], ablation_rows("tr"), [0.9, 5.2, 1.4, 1.1, 1.5, 1.1, 1.2, 1.4, 1.4, 1.1], font=8)
    figure("fig7_ablation", "Şekil 2. Ablation: her bileşen eklendikçe temiz ve bozulmuş doğruluk.")
    doc.add_paragraph("Tablo 3. Alt kümelere göre plaka doğruluğu (%).")
    table(ROB_HDR["tr"], robustness_rows("tr"))
    figure("fig9_robustness", "Şekil 3. Bozulma türlerine göre doğruluk: temel TrOCR ve TrOCR-Plaka.")
    figure("fig8_speed_accuracy", "Şekil 4. CPU gecikmesi ve doğruluk (uç cihaz senaryosu).", 10)

    doc.add_heading("4. Kısa yorum", 1)
    for s in COMMENT:
        doc.add_paragraph(s)

    doc.add_heading("5. Çalışan prototip", 1)
    doc.add_paragraph("Gradio arayüzü (app/app.py) üç modda çalışır: (i) görüntü yükleme, (ii) video yükleme — her "
                      "k'inci karede tespit + tanıma ve çoklu kare oylama, araç başına görünme süresi (otopark senaryosu), "
                      "(iii) web kamerası ile canlı tanıma. Plaka tespiti YOLO ağırlığı varsa YOLO ile, yoksa OpenCV "
                      "yedek tespitçisiyle yapılır. Gizlilik modu plakayı ekranda bulanıklaştırır; kayıt dosyasına "
                      "yalnızca tuzlanmış SHA-256 özeti yazılır (KVKK). Kurulum ve çalıştırma adımları README'dedir.")
    out = f"{R}/Deney_Raporu.docx"
    doc.save(out)
    return out


out = docx_report()

# ------------------------------------------------------------- özet markdown
with open(f"{R}/summary.md", "w", encoding="utf-8") as fh:
    def md(hdr, rows):
        fh.write("| " + " | ".join(hdr) + " |\n|" + "---|" * len(hdr) + "\n")
        for r in rows:
            fh.write("| " + " | ".join(str(c) for c in r) + " |\n")
        fh.write("\n")
    fh.write("## Karşılaştırma\n\n")
    md(COMP_HDR["tr"], comparison_rows("tr"))
    fh.write("## Ablation\n\n")
    md(ABL_HDR["tr"], ablation_rows("tr"))
    fh.write("## Alt kümeler\n\n")
    md(ROB_HDR["tr"], robustness_rows("tr"))
    fh.write("## Yorum\n\n" + "\n\n".join(COMMENT) + "\n")
print("Rapor:", out)
print(open(f"{R}/summary.md", encoding="utf-8").read())
