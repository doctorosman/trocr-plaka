"""run_all.sh'in Windows/PowerShell'de de çalışan Python sürümü.

    python run_all.py
    python run_all.py --steps 1500 --bs 16
    python run_all.py --seeds 42 1 2 --github https://github.com/... --video https://youtu.be/...
Kesilirse yeniden çalıştırın: tamamlanan adımlar atlanır.
"""
import argparse
import os
import shutil
import subprocess
import sys

os.environ.setdefault("PYTHONWARNINGS", "ignore")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ["PYTHONUTF8"] = "1"  # Türkçe Windows (cp1254) kodlama hatalarını önler
os.environ["PYTHONIOENCODING"] = "utf-8"
ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
PY = sys.executable

ap = argparse.ArgumentParser()
ap.add_argument("--steps", type=int, default=3000)
ap.add_argument("--bs", type=int, default=32)
ap.add_argument("--n_train", type=int, default=20000)
ap.add_argument("--n_test", type=int, default=1000)
ap.add_argument("--seeds", nargs="+", default=["42"])
ap.add_argument("--base", default="microsoft/trocr-small-printed")
ap.add_argument("--iam_models", default="small,base")
ap.add_argument("--iam_beams", type=int, default=10)
ap.add_argument("--workers", type=int, default=4)
ap.add_argument("--github", default="https://github.com/KULLANICI/trocr-plaka")
ap.add_argument("--video", default="https://youtu.be/VIDEO_LINKI")
a = ap.parse_args()


def run(*args):
    print("\n>>>", " ".join(args), flush=True)
    r = subprocess.run([PY, *args])
    if r.returncode != 0:
        sys.exit(f"HATA: komut başarısız oldu ({r.returncode}). Yukarıdaki çıktıyı kontrol edin.")


def train(name, *extra):
    if not os.path.exists(f"checkpoints/{name}/plaka_config.json"):
        run("scripts/train.py", "--run", name, "--base", a.base, "--steps", str(a.steps),
            "--bs", str(a.bs), "--workers", str(a.workers), *extra)


def evaluate(name, ck, *extra):
    if not os.path.exists(f"results/plates/{name}/eval.json"):
        run("scripts/evaluate.py", "--ckpt", f"checkpoints/{ck}", "--name", name, *extra)


# 1) Sentetik veri
if not os.path.exists("data/synth/test_jpeg/labels.csv"):
    run("scripts/make_synth.py", "--n_train", str(a.n_train), "--n_test", str(a.n_test))
# 2) Yeniden üretim (IAM)
if not os.path.exists("results/repro_iam.json"):
    run("scripts/reproduce_iam.py", "--models", a.iam_models, "--beams", str(a.iam_beams))

for seed in a.seeds:
    s = "" if seed == "42" else f"_s{seed}"
    # 3) Ablasyon zinciri
    train(f"A0_baseline{s}", "--seed", seed, "--vocab", "bpe", "--input", "stretch")
    if seed == "42":
        train("A1_char", "--seed", seed, "--vocab", "char", "--input", "stretch")
        train("A2_char_pad", "--seed", seed, "--vocab", "char", "--input", "pad")
        train("A3_aug", "--seed", seed, "--vocab", "char", "--input", "pad", "--aug")
    train(f"A4_lora{s}", "--seed", seed, "--vocab", "char", "--input", "pad", "--aug", "--lora")
    # 4) Değerlendirme
    evaluate(f"A0_baseline{s}", f"A0_baseline{s}", "--cpu_speed")
    if seed == "42":
        evaluate("A1_char", "A1_char")
        evaluate("A2_char_pad", "A2_char_pad")
        evaluate("A3_aug", "A3_aug")
    evaluate(f"A4_lora{s}", f"A4_lora{s}")
    evaluate(f"A5_constrained{s}", f"A4_lora{s}", "--constrained", "--cpu_speed")
# 5) INT8 (CPU)
evaluate("A6_int8", "A4_lora", "--constrained", "--int8", "--max_items", "300", "--speed_n", "30")
# 6) Rapor, grafikler, LaTeX tabloları
run("scripts/make_report.py", "--github", a.github, "--video", a.video)
# 7) LaTeX kaynaklarını zip'le
tmp = os.path.join("results", "_latex")
shutil.rmtree(tmp, ignore_errors=True)
for L in ("tr", "en"):
    shutil.copytree(os.path.join("paper", L), os.path.join(tmp, L),
                    ignore=shutil.ignore_patterns("*.aux", "*.log", "*.out", "*.blg", "*.bbl", "*.pdf"))
shutil.make_archive(os.path.join("results", "latex_kaynak"), "zip", tmp)
shutil.rmtree(tmp, ignore_errors=True)
print("\nBitti. Rapor: results/Deney_Raporu.docx · LaTeX: results/latex_kaynak.zip")
