"""TrOCR-Plaka çalışan prototip (Gradio).

Akış: görüntü/video/kamera -> plaka tespiti (YOLO ya da OpenCV yedeği) -> kırpma
-> TrOCR-Plaka (karakter sözlüğü + en-boy koruma + format kısıtlı kod çözme)
-> çoklu kare oylama -> sonuç. Kayıtlarda yalnızca tuzlanmış plaka özeti tutulur.

python app/app.py --ckpt checkpoints/A4_lora [--int8] [--share]
"""
import argparse
import csv
import os
import random
import sys
import tempfile
import time

import cv2
import gradio as gr
import numpy as np
import torch
from PIL import Image

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from plaka.degrade import apply_subset  # noqa: E402
from plaka.detect import PlateDetector, crop  # noqa: E402
from plaka.model import Recognizer  # noqa: E402
from plaka.synth import TEST_FONTS, make_sample  # noqa: E402
from plaka.vocab import format_plate, is_valid_plate  # noqa: E402
from plaka.vote import Tracker, plate_hash, vote  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default=os.environ.get("PLAKA_CKPT", "checkpoints/A4_lora"))
ap.add_argument("--int8", action="store_true", help="CPU'da INT8 nicemlenmiş model (uç cihaz)")
ap.add_argument("--beams", type=int, default=5)
ap.add_argument("--share", action="store_true")
ap.add_argument("--port", type=int, default=7860)
args = ap.parse_args()

device = "cuda" if torch.cuda.is_available() and not args.int8 else "cpu"
REC = Recognizer(args.ckpt, device=device, int8=args.int8, num_beams=args.beams, constrained=True)
DET = PlateDetector()
LOG = os.path.join(ROOT, "logs", "otopark_kayit.csv")
os.makedirs(os.path.dirname(LOG), exist_ok=True)
INFO = (f"Model: `{os.path.basename(args.ckpt)}` · cihaz: **{device}**{' · INT8' if args.int8 else ''} · "
        f"tespit: {DET.name} · ışın: {args.beams} · format kısıtlı kod çözme: açık")


def log_event(text, conf, source):
    new = not os.path.exists(LOG)
    with open(LOG, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["zaman", "plaka_ozeti_sha256", "guven", "kaynak"])
        w.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), plate_hash(text), f"{conf:.3f}", source])


def draw(rgb, box, text, conf, mask):
    out = rgb.copy()
    x1, y1, x2, y2 = box[:4]
    ok = is_valid_plate(text)
    col = (0, 200, 0) if ok else (230, 140, 0)
    cv2.rectangle(out, (x1, y1), (x2, y2), col, max(2, rgb.shape[1] // 400))
    if mask:  # gizlilik: plaka bölgesini bulanıklaştır
        roi = out[y1:y2, x1:x2]
        if roi.size:
            out[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (0, 0), 8)
    label = f"{format_plate(text)}  {conf:.2f}"
    fs = max(0.6, rgb.shape[1] / 1200)
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, 2)
    yy = max(th + 6, y1 - 6)
    cv2.rectangle(out, (x1, yy - th - 6), (x1 + tw + 6, yy + 4), col, -1)
    cv2.putText(out, label, (x1 + 3, yy), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def recognize_frame(rgb, mask=False):
    t0 = time.perf_counter()
    boxes = DET(rgb)
    crops = [crop(rgb, b) for b in boxes]
    crops_pil = [Image.fromarray(c) for c in crops if c.size]
    t1 = time.perf_counter()
    texts, confs = REC(crops_pil) if crops_pil else ([], [])
    t2 = time.perf_counter()
    out = rgb
    results = []
    for b, t, c in zip(boxes, texts, confs):
        out = draw(out, b, t, c, mask)
        results.append((t, c))
    return out, results, crops_pil, (t1 - t0) * 1000, (t2 - t1) * 1000


# ------------------------------------------------------------------ Görüntü
def on_image(img, mask):
    if img is None:
        return None, [], [], ""
    out, res, crops, td, tr = recognize_frame(img, mask)
    rows = []
    for t, c in res:
        log_event(t, c, "goruntu")
        rows.append([("•" * len(t)) if mask else format_plate(t), round(c, 3),
                     "evet" if is_valid_plate(t) else "hayır", plate_hash(t)])
    return out, rows, crops, f"tespit {td:.0f} ms · tanıma {tr:.0f} ms · toplam {td+tr:.0f} ms"


# ------------------------------------------------------------------ Video
def on_video(path, every, mask, progress=gr.Progress()):
    if not path:
        return None, []
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out_path = os.path.join(tempfile.mkdtemp(), "sonuc.mp4")
    wr = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    tr = Tracker(timeout_s=3.0)
    last, i, t_rec = None, 0, []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        rgb = frame[:, :, ::-1].copy()
        if i % max(1, int(every)) == 0:
            t = time.perf_counter()
            out, res, _, _, _ = recognize_frame(rgb, mask)
            t_rec.append(time.perf_counter() - t)
            for txt, c in res:
                trk = tr.update(txt, c, t=i / fps)
                if trk is not None:  # ekranda oylanmış sonucu göster
                    vtxt, _ = vote(trk["preds"])
                    cv2.putText(out, f"oylama: {format_plate(vtxt)}", (10, 40), cv2.FONT_HERSHEY_SIMPLEX,
                                1.0, (255, 255, 0), 2, cv2.LINE_AA)
            last = out
        wr.write(((last if last is not None else rgb)[:, :, ::-1]).astype(np.uint8))
        i += 1
        if i % 10 == 0:
            progress(min(i / n, 1.0), desc="video işleniyor")
    wr.release()
    rows = tr.summary(show_text=not mask)
    for r in rows:
        log_event(r[0], r[3], "video")
    fps_eff = 1.0 / (sum(t_rec) / len(t_rec)) if t_rec else 0
    rows.append(["— işlenen kare hızı (FPS) —", "", "", round(fps_eff, 1), "", ""])
    return out_path, rows


# ------------------------------------------------------------------ Kamera
def on_stream(frame, state, mask):
    if frame is None:
        return None, state, []
    state = state or Tracker(timeout_s=4.0)
    out, res, _, td, trm = recognize_frame(frame, mask)
    for t, c in res:
        state.update(t, c)
    fps = 1000.0 / max(td + trm, 1)
    cv2.putText(out, f"{fps:.1f} FPS", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 0), 2)
    return out, state, state.summary(show_text=not mask)


def make_examples():
    d = os.path.join(ROOT, "examples")
    os.makedirs(d, exist_ok=True)
    rng = random.Random(7)
    paths = []
    for k, sub in enumerate(["clean", "blur", "lowres", "night", "oblique"]):
        p = os.path.join(d, f"ornek_{sub}.png")
        if not os.path.exists(p):
            img, _ = make_sample(rng, TEST_FONTS)
            if sub != "clean":
                img = apply_subset(img, sub, rng)
            img.save(p)
        paths.append([p])
    return paths


with gr.Blocks(title="TrOCR-Plaka", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# TrOCR-Plaka — Bozulmaya dayanıklı Türk plakası tanıma\n" + INFO +
                "\n\nKVKK: ham görüntüler saklanmaz; kayıt dosyasına yalnızca tuzlanmış plaka özeti yazılır.")
    mask = gr.Checkbox(label="Gizlilik modu (plakayı ekranda maskele)", value=False)
    with gr.Tab("Görüntü"):
        with gr.Row():
            inp = gr.Image(type="numpy", label="Araç veya plaka görüntüsü")
            out = gr.Image(type="numpy", label="Sonuç")
        btn = gr.Button("Tanı", variant="primary")
        timing = gr.Markdown()
        table = gr.Dataframe(headers=["plaka", "güven", "format geçerli", "özet (SHA-256)"], label="Okunan plakalar")
        gal = gr.Gallery(label="Kırpılan plakalar", height=160, columns=4)
        gr.Examples(make_examples(), inputs=[inp])
        btn.click(on_image, [inp, mask], [out, table, gal, timing])
    with gr.Tab("Video"):
        with gr.Row():
            vin = gr.Video(label="Video yükle")
            vout = gr.Video(label="İşlenmiş video")
        every = gr.Slider(1, 15, value=3, step=1, label="Her kaçıncı kare işlensin")
        vbtn = gr.Button("Videoyu işle", variant="primary")
        vtab = gr.Dataframe(headers=["plaka (oylanmış)", "özet", "kare sayısı", "güven", "format geçerli",
                                     "görünme süresi (s)"], label="Araç izleri (otopark giriş-çıkış senaryosu)")
        vbtn.click(on_video, [vin, every, mask], [vout, vtab])
    with gr.Tab("Canlı kamera"):
        st = gr.State()
        with gr.Row():
            cam = gr.Image(sources=["webcam"], streaming=True, type="numpy", label="Web kamerası")
            cout = gr.Image(type="numpy", label="Canlı sonuç")
        ctab = gr.Dataframe(headers=["plaka (oylanmış)", "özet", "kare sayısı", "güven", "format geçerli",
                                     "görünme süresi (s)"])
        cam.stream(on_stream, [cam, st, mask], [cout, st, ctab])

if __name__ == "__main__":
    demo.queue().launch(server_name="0.0.0.0", server_port=args.port, share=args.share)
