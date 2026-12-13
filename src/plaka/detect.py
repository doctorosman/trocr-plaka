"""Plaka tespiti: YOLO ağırlığı varsa YOLO, yoksa OpenCV tabanlı yedek tespitçi."""
from __future__ import annotations

import os
from typing import List, Tuple

import cv2
import numpy as np

Box = Tuple[int, int, int, int, float]  # x1, y1, x2, y2, skor


class PlateDetector:
    def __init__(self, weights: str | None = None, conf: float = 0.25):
        weights = weights or os.environ.get("PLATE_YOLO", "weights/plate_yolo.pt")
        self.yolo = None
        self.conf = conf
        if weights and os.path.exists(weights):
            try:
                from ultralytics import YOLO
                self.yolo = YOLO(weights)
                self.name = f"YOLO ({os.path.basename(weights)})"
            except Exception as e:  # pragma: no cover
                print("YOLO yüklenemedi, OpenCV yedeğine geçiliyor:", e)
        if self.yolo is None:
            self.name = "OpenCV (kenar + kontur yedeği)"

    def __call__(self, rgb: np.ndarray, max_plates: int = 4) -> List[Box]:
        h, w = rgb.shape[:2]
        # Zaten kırpılmış bir plaka görüntüsü ise doğrudan tamamını kullan
        if w / max(h, 1) > 2.3 and h < 260:
            return [(0, 0, w, h, 1.0)]
        if self.yolo is not None:
            r = self.yolo.predict(rgb[:, :, ::-1], conf=self.conf, verbose=False)[0]
            boxes = [(*map(int, b.xyxy[0].tolist()), float(b.conf)) for b in r.boxes]
            return sorted(boxes, key=lambda b: -b[4])[:max_plates]
        return self._opencv(rgb, max_plates)

    @staticmethod
    def _opencv(rgb, max_plates):
        h, w = rgb.shape[:2]
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        gray = cv2.bilateralFilter(gray, 9, 50, 50)
        # koyu karakterler açık zemin üzerinde -> blackhat + yatay kapama
        bh = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (25, 9)))
        gx = cv2.convertScaleAbs(cv2.Sobel(bh, cv2.CV_32F, 1, 0, ksize=3))
        gx = cv2.GaussianBlur(gx, (5, 5), 0)
        _, th = cv2.threshold(gx, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (max(15, w // 40), 5)))
        th = cv2.erode(th, None, iterations=1)
        th = cv2.dilate(th, None, iterations=2)
        cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cands = []
        for c in cnts:
            x, y, bw, bh_ = cv2.boundingRect(c)
            ar = bw / max(bh_, 1)
            area = bw * bh_ / (w * h)
            if 2.0 < ar < 7.5 and 0.001 < area < 0.25:
                light = gray[y:y + bh_, x:x + bw].mean() / 255.0
                cands.append((x, y, x + bw, y + bh_, float(0.5 * light + 0.5 * min(area * 20, 1))))
        cands.sort(key=lambda b: -b[4])
        if not cands:
            return [(0, 0, w, h, 0.0)]
        out = []
        for b in cands:
            if all(_iou(b, o) < 0.3 for o in out):
                out.append(b)
            if len(out) >= max_plates:
                break
        return out


def _iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / max(u, 1)


def crop(rgb, box, margin=0.06):
    h, w = rgb.shape[:2]
    x1, y1, x2, y2 = box[:4]
    mx, my = int((x2 - x1) * margin), int((y2 - y1) * margin * 2)
    return rgb[max(0, y1 - my):min(h, y2 + my), max(0, x1 - mx):min(w, x2 + mx)]
