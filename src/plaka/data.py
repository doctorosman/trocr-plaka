"""Plaka veri seti (labels.csv: filename,text) ve toplama fonksiyonu."""
from __future__ import annotations

import csv
import os
import random

import torch
from PIL import Image
from torch.utils.data import Dataset

from .degrade import random_degrade
from .model import preprocess
from .vocab import CharTokenizer, format_plate, normalize


def read_labels(root: str):
    with open(os.path.join(root, "labels.csv"), newline="", encoding="utf-8") as f:
        return [(os.path.join(root, r["filename"]), normalize(r["text"])) for r in csv.DictReader(f)]


class PlateDataset(Dataset):
    def __init__(self, root, image_processor, tokenizer, vocab="char", input_mode="pad",
                 augment=False, seed=0, max_items=None):
        self.items = read_labels(root)[:max_items]
        self.ip, self.tok = image_processor, tokenizer
        self.vocab, self.input_mode, self.augment = vocab, input_mode, augment
        self.rng = random.Random(seed)

    def __len__(self):
        return len(self.items)

    def encode_label(self, text):
        if self.vocab == "char":
            return self.tok.encode(text)
        # BPE temel modeli: metin plakada yazıldığı gibi (boşluklu) verilir
        return self.tok(format_plate(text), add_special_tokens=True).input_ids[:32]

    def __getitem__(self, i):
        path, text = self.items[i]
        img = Image.open(path).convert("RGB")
        if self.augment:
            img = random_degrade(img, self.rng)
        img = preprocess(img, self.input_mode)
        pv = self.ip(img, return_tensors="pt").pixel_values[0]
        return pv, torch.tensor(self.encode_label(text)), text


def collate(batch):
    pv = torch.stack([b[0] for b in batch])
    L = max(len(b[1]) for b in batch)
    labels = torch.full((len(batch), L), -100, dtype=torch.long)
    for i, b in enumerate(batch):
        labels[i, : len(b[1])] = b[1]
    return pv, labels, [b[2] for b in batch]
