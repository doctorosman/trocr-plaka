"""TrOCR yükleme, karakter sözlüğüne dönüştürme, LoRA, nicemleme ve tahmin."""
from __future__ import annotations

import copy
import json
import os
import time
from typing import List, Optional

import numpy as np
import torch
from PIL import Image
from torch import nn

from .vocab import CharTokenizer, normalize

CFG_NAME = "plaka_config.json"


# --------------------------------------------------------------------------
# Girdi ön işleme
# --------------------------------------------------------------------------
def preprocess(img: Image.Image, mode: str = "stretch", size: int = 384) -> Image.Image:
    """'stretch': makaledeki gibi kareye zorla (en-boy bozulur).
    'pad': en-boy oranını koruyarak ölçekle, kenar rengiyle doldur."""
    img = img.convert("RGB")
    if mode == "stretch":
        return img.resize((size, size), Image.BICUBIC)
    if mode == "pad":
        w, h = img.size
        s = min(size / w, size / h)
        nw, nh = max(1, round(w * s)), max(1, round(h * s))
        r = img.resize((nw, nh), Image.BICUBIC)
        a = np.array(img)
        border = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
        fill = tuple(int(v) for v in np.median(border, axis=0))
        canvas = Image.new("RGB", (size, size), fill)
        canvas.paste(r, ((size - nw) // 2, (size - nh) // 2))
        return canvas
    raise ValueError(mode)


# --------------------------------------------------------------------------
# Model kurulumları
# --------------------------------------------------------------------------
def load_pretrained(name: str):
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel
    proc = TrOCRProcessor.from_pretrained(name)
    model = VisionEncoderDecoderModel.from_pretrained(name)
    tok = proc.tokenizer
    cfg = model.config
    if cfg.decoder_start_token_id is None:
        cfg.decoder_start_token_id = tok.cls_token_id
    if cfg.pad_token_id is None:
        cfg.pad_token_id = tok.pad_token_id
    if cfg.eos_token_id is None:
        cfg.eos_token_id = tok.sep_token_id
    return model, proc.image_processor, tok


def _old_id(tok, c: str) -> Optional[int]:
    unk = getattr(tok, "unk_token_id", None)
    for cand in (c, "▁" + c, "Ġ" + c, c.lower(), "▁" + c.lower()):
        i = tok.convert_tokens_to_ids(cand)
        if i is not None and i != unk:
            return i
    ids = tok(c, add_special_tokens=False).input_ids
    return ids[-1] if ids else None


def convert_to_char_vocab(model, old_tok, char_tok: CharTokenizer):
    """Kod çözücünün BPE sözlüğünü plaka karakter sözlüğüyle değiştirir.
    Yeni gömme ve çıktı satırları, BPE'deki tek karakterlik belirteçlerden
    başlatılır (yakınsamayı hızlandırır; öneri §3.3 risk B planı)."""
    dec = model.decoder
    old_emb = dec.get_input_embeddings()
    old_out = dec.get_output_embeddings()
    d = old_emb.weight.shape[1]
    V = char_tok.vocab_size
    cfg = model.config
    special_map = {
        char_tok.pad_token_id: cfg.pad_token_id,
        char_tok.bos_token_id: cfg.decoder_start_token_id,
        char_tok.eos_token_id: cfg.eos_token_id,
        char_tok.unk_token_id: getattr(old_tok, "unk_token_id", None),
    }
    idx = []
    for i, s in enumerate(char_tok.itos):
        j = special_map.get(i) if i < 4 else _old_id(old_tok, s)
        idx.append(j if j is not None else -1)

    new_emb = copy.deepcopy(old_emb)
    w = torch.empty(V, d).normal_(0, 0.02)
    ow = torch.empty(V, d).normal_(0, 0.02)
    for i, j in enumerate(idx):
        if j >= 0:
            w[i] = old_emb.weight.data[j]
            ow[i] = old_out.weight.data[j]
    new_emb.weight = nn.Parameter(w)
    new_emb.num_embeddings = V
    new_emb.padding_idx = char_tok.pad_token_id
    new_out = nn.Linear(d, V, bias=old_out.bias is not None)
    new_out.weight = nn.Parameter(ow)
    if old_out.bias is not None:
        new_out.bias.data.zero_()
    dec.set_input_embeddings(new_emb)
    dec.set_output_embeddings(new_out)

    for c in (dec.config, cfg.decoder):
        c.vocab_size = V
        c.tie_word_embeddings = False
        c.pad_token_id, c.bos_token_id, c.eos_token_id = 0, 1, 2
        c.decoder_start_token_id = 1
    cfg.tie_word_embeddings = False
    cfg.vocab_size = V
    cfg.pad_token_id, cfg.eos_token_id, cfg.decoder_start_token_id = 0, 2, 1
    gc = model.generation_config
    gc.pad_token_id, gc.eos_token_id, gc.decoder_start_token_id, gc.bos_token_id = 0, 2, 1, 1
    n_init = sum(1 for j in idx if j >= 0)
    return n_init


def apply_lora(model, char_vocab: bool, r: int = 16, alpha: int = 32, dropout: float = 0.05):
    from peft import LoraConfig, get_peft_model
    names = {n.split(".")[-1] for n, m in model.named_modules() if isinstance(m, nn.Linear)}
    targets = [t for t in ("query", "value", "q_proj", "v_proj") if t in names]
    save = ["embed_tokens", "output_projection"] if char_vocab else None
    conf = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout,
                      target_modules=targets, modules_to_save=save, bias="none")
    return get_peft_model(model, conf)


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, train


def quantize_int8(model):
    model = model.to("cpu").eval()
    return torch.ao.quantization.quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)


def model_size_mb(model) -> float:
    import io
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.tell() / 2**20


# --------------------------------------------------------------------------
# Kayıt / yükleme
# --------------------------------------------------------------------------
def save_checkpoint(path, model, image_processor, tokenizer, plaka_cfg: dict):
    os.makedirs(path, exist_ok=True)
    model.save_pretrained(path)
    image_processor.save_pretrained(path)
    if plaka_cfg["vocab"] == "bpe":
        tokenizer.save_pretrained(path)
    with open(os.path.join(path, CFG_NAME), "w", encoding="utf-8") as f:
        json.dump(plaka_cfg, f, indent=2)


class Recognizer:
    """Eğitilmiş bir kontrol noktasıyla plaka okuma (değerlendirme + prototip)."""

    def __init__(self, path: str, device: str = "cpu", int8: bool = False,
                 num_beams: int = 5, constrained: bool = False):
        from transformers import AutoImageProcessor, AutoTokenizer, VisionEncoderDecoderModel
        with open(os.path.join(path, CFG_NAME)) as f:
            self.cfg = json.load(f)
        self.image_processor = AutoImageProcessor.from_pretrained(path)
        model = VisionEncoderDecoderModel.from_pretrained(path).eval()
        if self.cfg["vocab"] == "char":
            self.tok = CharTokenizer()
            self.max_new = 12
        else:
            self.tok = AutoTokenizer.from_pretrained(path)
            self.max_new = 24
        if int8:
            model, device = quantize_int8(model), "cpu"
        self.model, self.device = model.to(device), device
        self.num_beams = num_beams
        self.constrained = constrained and self.cfg["vocab"] == "char"

    @torch.no_grad()
    def __call__(self, images: List[Image.Image]):
        x = [preprocess(im, self.cfg["input"]) for im in images]
        pv = self.image_processor(x, return_tensors="pt").pixel_values.to(self.device)
        kw = dict(num_beams=self.num_beams, max_new_tokens=self.max_new,
                  output_scores=True, return_dict_in_generate=True, early_stopping=True)
        if self.constrained:
            kw["prefix_allowed_tokens_fn"] = self.tok.prefix_allowed_tokens_fn()
        out = self.model.generate(pv, **kw)
        texts = self.tok.batch_decode(out.sequences, skip_special_tokens=True)
        if getattr(out, "sequences_scores", None) is not None:
            conf = out.sequences_scores.exp().tolist()
        else:  # açgözlü kod çözme: adım olasılıklarının geometrik ortalaması
            lp = self.model.compute_transition_scores(out.sequences, out.scores, normalize_logits=True)
            conf = lp.mean(-1).exp().tolist()
        return [normalize(t) for t in texts], conf
