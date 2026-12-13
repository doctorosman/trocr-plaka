"""Çoklu kare oylama ve basit plaka izleme (video / kamera)."""
from __future__ import annotations

import hashlib
import os
import time
from collections import Counter, defaultdict

from .metrics import levenshtein
from .vocab import is_valid_plate

SALT = os.environ.get("PLAKA_SALT", "ders-demo-tuzu")


def plate_hash(text: str) -> str:
    """KVKK: kayıtta plaka yerine tuzlanmış SHA-256 özeti tutulur."""
    return hashlib.sha256((SALT + text).encode()).hexdigest()[:16]


def vote(preds):
    """preds: [(metin, güven)]. Önce en sık uzunluk, sonra konum bazında
    güven ağırlıklı çoğunluk oyu."""
    preds = [(t, c) for t, c in preds if t]
    if not preds:
        return "", 0.0
    L = Counter(len(t) for t, _ in preds).most_common(1)[0][0]
    same = [(t, c) for t, c in preds if len(t) == L]
    out = []
    for i in range(L):
        w = defaultdict(float)
        for t, c in same:
            w[t[i]] += c
        out.append(max(w, key=w.get))
    text = "".join(out)
    conf = sum(c for t, c in same if t == text) / max(sum(c for _, c in same), 1e-9)
    return text, conf


class Tracker:
    def __init__(self, max_dist: int = 2, timeout_s: float = 5.0):
        self.tracks = []  # {preds, first, last}
        self.max_dist, self.timeout = max_dist, timeout_s

    def update(self, text, conf, t=None):
        t = time.time() if t is None else t
        if not text:
            return None
        best, bd = None, 99
        for tr in self.tracks:
            d = levenshtein(vote(tr["preds"])[0], text)
            if d < bd and t - tr["last"] < self.timeout:
                best, bd = tr, d
        if best is None or bd > self.max_dist:
            best = {"preds": [], "first": t, "last": t}
            self.tracks.append(best)
        best["preds"].append((text, conf))
        best["last"] = t
        return best

    def summary(self, show_text: bool = True):
        rows = []
        for tr in self.tracks:
            txt, c = vote(tr["preds"])
            rows.append([txt if show_text else "•" * len(txt), plate_hash(txt), len(tr["preds"]),
                         round(c, 2), "evet" if is_valid_plate(txt) else "hayır",
                         round(tr["last"] - tr["first"], 1)])
        return rows
