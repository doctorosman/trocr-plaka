"""Türk plaka alfabesi, karakter düzeyinde sözlük ve plaka formatı kuralları."""
from __future__ import annotations

import re
from typing import List, Optional

DIGITS = "0123456789"
# Türk plakalarında kullanılan 23 harf (Ç, Ğ, İ, Ö, Ş, Ü, Q, W, X kullanılmaz)
LETTERS = "ABCDEFGHIJKLMNOPRSTUVYZ"
PLATE_CHARS = DIGITS + LETTERS

# (harf sayısı, izin verilen rakam sayıları)
PLATE_PATTERNS = {1: (4, 5), 2: (3, 4), 3: (2, 3)}
PLATE_RE = re.compile(r"^(0[1-9]|[1-7][0-9]|8[01])([A-Z]{1,3})([0-9]{2,5})$")


def normalize(text: str) -> str:
    """Karşılaştırma için: büyük harf, yalnızca harf-rakam."""
    text = text.upper().replace("İ", "I")
    return "".join(c for c in text if c.isalnum())


def is_valid_plate(s: str) -> bool:
    m = PLATE_RE.match(s)
    if not m:
        return False
    k, d = len(m.group(2)), len(m.group(3))
    return d in PLATE_PATTERNS[k] and all(c in LETTERS for c in m.group(2))


def is_valid_prefix(s: str) -> bool:
    """s, geçerli bir plakanın öneki olabilir mi?"""
    if len(s) == 0:
        return True
    if s[0] not in "012345678":
        return False
    if len(s) >= 2:
        if not s[:2].isdigit():
            return False
        il = int(s[:2])
        if il < 1 or il > 81:
            return False
    rest = s[2:]
    # harf bloğu
    i = 0
    while i < len(rest) and rest[i] in LETTERS:
        i += 1
    letters, digits = rest[:i], rest[i:]
    if len(letters) > 3:
        return False
    if digits and not digits.isdigit():
        return False
    if digits and len(letters) == 0:
        return False
    if len(letters) == 0:
        return True
    return len(digits) <= max(PLATE_PATTERNS[len(letters)])


def format_plate(s: str) -> str:
    """'34ABC123' -> '34 ABC 123' (görüntüye yazmak için)."""
    m = re.match(r"^(\d{2})([A-Z]+)(\d+)$", s)
    return f"{m.group(1)} {m.group(2)} {m.group(3)}" if m else s


class CharTokenizer:
    """Plaka karakterleri için karakter düzeyinde sözlük.

    Kimlikler: 0=<pad>, 1=<s>, 2=</s>, 3=<unk>, 4.. = PLATE_CHARS
    """

    pad_token_id = 0
    bos_token_id = 1
    eos_token_id = 2
    unk_token_id = 3

    def __init__(self, chars: str = PLATE_CHARS):
        self.chars = chars
        self.specials = ["<pad>", "<s>", "</s>", "<unk>"]
        self.itos = self.specials + list(chars)
        self.stoi = {c: i for i, c in enumerate(self.itos)}

    def __len__(self):
        return len(self.itos)

    @property
    def vocab_size(self):
        return len(self.itos)

    def encode(self, text: str, max_length: int = 16) -> List[int]:
        text = normalize(text)
        ids = [self.stoi.get(c, self.unk_token_id) for c in text][: max_length - 1]
        return ids + [self.eos_token_id]

    def decode(self, ids, skip_special_tokens: bool = True) -> str:
        out = []
        for i in ids:
            i = int(i)
            if i == self.eos_token_id and skip_special_tokens:
                break
            if i < len(self.specials):
                if not skip_special_tokens:
                    out.append(self.itos[i])
                continue
            out.append(self.itos[i])
        return "".join(out)

    def batch_decode(self, seqs, skip_special_tokens: bool = True) -> List[str]:
        return [self.decode(s, skip_special_tokens) for s in seqs]

    # ---- format kısıtlı kod çözme -------------------------------------
    def prefix_allowed_tokens_fn(self):
        char_ids = {c: self.stoi[c] for c in self.chars}

        def fn(batch_id, input_ids):
            prefix = self.decode(input_ids.tolist()[1:])  # ilk belirteç = başlangıç
            allowed = [i for c, i in char_ids.items() if is_valid_prefix(prefix + c)]
            if is_valid_plate(prefix):
                allowed.append(self.eos_token_id)
            if not allowed:  # güvenlik: hiçbir şey yoksa bitir
                allowed = [self.eos_token_id]
            return allowed

        return fn
