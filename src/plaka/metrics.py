"""Başarı ölçütleri: plaka doğruluğu, CER, McNemar, önyükleme güven aralığı."""
from __future__ import annotations

import math
import random
from typing import List, Sequence


def levenshtein(a: Sequence, b: Sequence) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(preds: List[str], refs: List[str]) -> float:
    e = sum(levenshtein(p, r) for p, r in zip(preds, refs))
    n = sum(len(r) for r in refs)
    return 100.0 * e / max(n, 1)


def accuracy(preds: List[str], refs: List[str]) -> float:
    return 100.0 * sum(p == r for p, r in zip(preds, refs)) / max(len(refs), 1)


def mcnemar(correct_a: List[bool], correct_b: List[bool]) -> dict:
    """Süreklilik düzeltmeli McNemar testi (ki-kare, sd=1)."""
    b = sum(1 for x, y in zip(correct_a, correct_b) if x and not y)
    c = sum(1 for x, y in zip(correct_a, correct_b) if y and not x)
    if b + c == 0:
        return {"b": b, "c": c, "chi2": 0.0, "p": 1.0}
    chi2 = (abs(b - c) - 1) ** 2 / (b + c)
    p = math.erfc(math.sqrt(chi2 / 2))  # sd=1 ki-kare kuyruk olasılığı
    return {"b": b, "c": c, "chi2": chi2, "p": p}


def bootstrap_ci(correct: List[bool], n: int = 1000, seed: int = 0, alpha: float = 0.05):
    rng = random.Random(seed)
    m = len(correct)
    stats = sorted(100.0 * sum(correct[rng.randrange(m)] for _ in range(m)) / m for _ in range(n))
    return stats[int(n * alpha / 2)], stats[int(n * (1 - alpha / 2)) - 1]
