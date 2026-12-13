#!/usr/bin/env bash
# Tüm deneyler: veri üretimi -> yeniden üretim (IAM) -> ablasyon eğitimleri -> değerlendirme -> rapor
# Kesilirse yeniden çalıştırın: tamamlanan adımlar atlanır.
#   STEPS=2000 bash run_all.sh        # daha kısa eğitim
#   SEEDS="42 1 2" bash run_all.sh    # ana karşılaştırmayı 3 tohumla tekrarla
set -euo pipefail
export PYTHONWARNINGS=ignore TOKENIZERS_PARALLELISM=false

STEPS=${STEPS:-3000}
BS=${BS:-32}
N_TRAIN=${N_TRAIN:-20000}
N_TEST=${N_TEST:-1000}
SEEDS=${SEEDS:-42}
BASE=${BASE:-microsoft/trocr-small-printed}
IAM_MODELS=${IAM_MODELS:-small,base}
IAM_BEAMS=${IAM_BEAMS:-10}

# 1) Sentetik veri
[ -f data/synth/test_jpeg/labels.csv ] || python scripts/make_synth.py --n_train "$N_TRAIN" --n_test "$N_TEST"

# 2) Temel makalenin yeniden üretimi (IAM)
[ -f results/repro_iam.json ] || python scripts/reproduce_iam.py --models "$IAM_MODELS" --beams "$IAM_BEAMS"

train() {  # $1=ad  $2...=ek argümanlar
  local run=$1; shift
  [ -f "checkpoints/$run/plaka_config.json" ] || \
    python scripts/train.py --run "$run" --base "$BASE" --steps "$STEPS" --bs "$BS" "$@"
}
evaluate() {  # $1=ad  $2=ckpt  $3...=ek argümanlar
  local name=$1 ck=$2; shift 2
  [ -f "results/plates/$name/eval.json" ] || python scripts/evaluate.py --ckpt "checkpoints/$ck" --name "$name" "$@"
}

for SEED in $SEEDS; do
  S=""; [ "$SEED" = "42" ] || S="_s$SEED"
  # 3) Ablasyon zinciri (her adım bir öncekine bir bileşen ekler)
  train A0_baseline$S   --seed "$SEED" --vocab bpe  --input stretch                 # makale yöntemi
  if [ "$SEED" = "42" ]; then
    train A1_char       --seed "$SEED" --vocab char --input stretch                 # + karakter sözlüğü
    train A2_char_pad   --seed "$SEED" --vocab char --input pad                     # + en-boy koruma
    train A3_aug        --seed "$SEED" --vocab char --input pad --aug               # + bozulma artırma
  fi
  train A4_lora$S       --seed "$SEED" --vocab char --input pad --aug --lora        # + LoRA (tam model)

  # 4) Değerlendirme
  evaluate A0_baseline$S A0_baseline$S --cpu_speed
  if [ "$SEED" = "42" ]; then
    evaluate A1_char   A1_char
    evaluate A2_char_pad A2_char_pad
    evaluate A3_aug    A3_aug
  fi
  evaluate A4_lora$S        A4_lora$S
  evaluate A5_constrained$S A4_lora$S --constrained --cpu_speed                     # + format kısıtlı kod çözme
done
# 5) Uç cihaz senaryosu: INT8 nicemleme (CPU, 300 örneklik alt kümeler)
evaluate A6_int8 A4_lora --constrained --int8 --max_items 300 --speed_n 30

# 6) Tablolar, grafikler, Word raporu, LaTeX tabloları/makroları
python scripts/make_report.py --github "${GITHUB_URL:-https://github.com/KULLANICI/trocr-plaka}" --video "${VIDEO_URL:-https://youtu.be/VIDEO_LINKI}"
# 7) LaTeX kaynaklarını paketle (Overleaf'e yüklemeye hazır)
(cd paper && rm -f ../results/latex_kaynak.zip && zip -qr ../results/latex_kaynak.zip tr en -x "*.aux" "*.log" "*.out" "*.blg" "*.bbl" "*.pdf")
echo "Bitti. Rapor: results/Deney_Raporu.docx  Makale dosyaları: paper/tr, paper/en"
