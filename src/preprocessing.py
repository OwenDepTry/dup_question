"""Tiền xử lý dùng chung: đọc config, cố định seed, tokenizer EN/VI, vocabulary, padding."""
from __future__ import annotations

import json
import os
import random
import re
import unicodedata
import warnings
from collections import Counter
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np
import yaml

PAD_TOKEN, UNK_TOKEN = "<pad>", "<unk>"
PAD_IDX, UNK_IDX = 0, 1
SPLITS = ("train", "val", "test")


# ----------------------------------------------------------------------------
# Config, đường dẫn, seed
# ----------------------------------------------------------------------------
def load_config(path: str | Path = "config.yaml") -> dict:
    """Đọc config.yaml; lưu thư mục gốc vào khóa `_root` để giải đường dẫn tương đối."""
    path = Path(path).resolve()
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["_root"] = str(path.parent)
    return cfg


def resolve_path(cfg: dict, rel: str | Path | None) -> Path | None:
    """Đổi đường dẫn tương đối (so với thư mục config) thành tuyệt đối."""
    if rel is None:
        return None
    p = Path(rel)
    return p if p.is_absolute() else Path(cfg["_root"]) / p


def get_path(cfg: dict, key: str) -> Path | None:
    """Lấy đường dẫn tuyệt đối từ mục `paths` của config."""
    return resolve_path(cfg, cfg["paths"][key])


def split_paths(cfg: dict, dataset: str) -> dict[str, Path]:
    """Đường dẫn file cặp đã xử lý cho từng tập, ví dụ data/processed/quora_train.csv."""
    out_dir = get_path(cfg, "processed_dir")
    return {s: out_dir / f"{dataset}_{s}.csv" for s in SPLITS}


def set_seed(seed: int) -> None:
    """Cố định seed cho random, numpy và torch (nếu đã cài)."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ----------------------------------------------------------------------------
# Chuẩn hóa và tách từ
# ----------------------------------------------------------------------------
_WS_RE = re.compile(r"\s+")
_EN_TOKEN_RE = re.compile(r"[a-z0-9]+")
_PUNCT_ONLY_RE = re.compile(r"^[\W_]+$")
_EN_CONTRACTIONS = [
    ("won't", "will not"), ("can't", "can not"), ("n't", " not"), ("'re", " are"),
    ("'s", " "), ("'m", " am"), ("'ll", " will"), ("'d", " would"), ("'ve", " have"),
]


def normalize_text(text) -> str:
    """Chuẩn hóa Unicode NFC, chữ thường, gộp khoảng trắng. Giá trị không phải chuỗi -> ''."""
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFC", text).lower().replace("’", "'")
    return _WS_RE.sub(" ", text).strip()


def strip_accents(text: str) -> str:
    """Bỏ dấu tiếng Việt (giữ hoa/thường), đ -> d. Dùng để tăng cường dữ liệu không dấu."""
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFD", text.replace("đ", "d").replace("Đ", "D"))
    return unicodedata.normalize("NFC", "".join(c for c in text if unicodedata.category(c) != "Mn"))


def tokenize_en(text) -> list[str]:
    """Tách từ tiếng Anh: chữ thường, mở rộng viết tắt, giữ token chữ/số."""
    text = normalize_text(text)
    for short, full in _EN_CONTRACTIONS:
        text = text.replace(short, full)
    return _EN_TOKEN_RE.findall(text)


_VI_BACKENDS: dict[str, Callable[[str], str]] = {}


def _get_vi_backend(preferred: str = "pyvi") -> tuple[str, Callable[[str], str]]:
    """Trả về (tên, hàm tách từ). Thử `preferred` trước, rồi thư viện còn lại, cuối cùng tách theo khoảng trắng."""
    order = [preferred] + [b for b in ("pyvi", "underthesea") if b != preferred]
    for name in order:
        if name in _VI_BACKENDS:
            return name, _VI_BACKENDS[name]
        try:
            if name == "pyvi":
                from pyvi import ViTokenizer
                fn = ViTokenizer.tokenize
            elif name == "underthesea":
                from underthesea import word_tokenize

                def fn(s: str) -> str:
                    return word_tokenize(s, format="text")
            else:
                continue
            fn("kiểm tra")  # gọi thử để chắc thư viện hoạt động
            _VI_BACKENDS[name] = fn
            return name, fn
        except Exception:  # thư viện thiếu hoặc lỗi -> thử cái tiếp theo
            continue
    if "whitespace" not in _VI_BACKENDS:
        warnings.warn("Không dùng được pyvi/underthesea; tách từ tiếng Việt theo khoảng trắng.")
        _VI_BACKENDS["whitespace"] = lambda s: s
    return "whitespace", _VI_BACKENDS["whitespace"]


def tokenize_vi(text, backend: str = "pyvi") -> list[str]:
    """Tách từ tiếng Việt: NFC + chữ thường, tách từ ghép (nối bằng '_'), bỏ token chỉ gồm dấu câu."""
    text = normalize_text(text)
    if not text:
        return []
    _, fn = _get_vi_backend(backend)
    return [t for t in fn(text).split() if not _PUNCT_ONLY_RE.match(t)]


def get_tokenizer(lang: str, cfg: dict | None = None) -> Callable[[str], list[str]]:
    """Trả về hàm tách từ theo ngôn ngữ ('en' hoặc 'vi')."""
    if lang == "en":
        return tokenize_en
    if lang == "vi":
        backend = (cfg or {}).get("preprocessing", {}).get("vi_tokenizer", "pyvi")
        return lambda text: tokenize_vi(text, backend=backend)
    raise ValueError(f"Ngôn ngữ không hỗ trợ: {lang!r} (chỉ 'en' hoặc 'vi')")


def dataset_lang(dataset: str) -> str:
    """Ánh xạ tên bộ dữ liệu sang ngôn ngữ."""
    mapping = {"quora": "en", "vi_faq": "vi"}
    if dataset not in mapping:
        raise ValueError(f"Bộ dữ liệu không hỗ trợ: {dataset!r}")
    return mapping[dataset]


def tokenize_corpus(texts: Iterable, tokenize: Callable[[str], list[str]]) -> list[list[str]]:
    """Tách từ cho cả danh sách câu."""
    return [tokenize(t) for t in texts]


# ----------------------------------------------------------------------------
# Vocabulary và padding (dùng cho MaLSTM)
# ----------------------------------------------------------------------------
class Vocab:
    """Ánh xạ token <-> chỉ số. Chỉ số 0 = <pad>, 1 = <unk>."""

    def __init__(self, itos: Sequence[str]):
        self.itos = list(itos)
        self.stoi = {tok: i for i, tok in enumerate(self.itos)}
        assert self.itos[PAD_IDX] == PAD_TOKEN and self.itos[UNK_IDX] == UNK_TOKEN

    @classmethod
    def build(cls, token_lists: Iterable[list[str]], min_freq: int = 1,
              max_size: int | None = None) -> "Vocab":
        """Xây vocabulary từ token (chỉ gọi trên tập train). Sắp theo tần suất giảm dần, rồi theo chữ cái."""
        counter: Counter = Counter()
        for toks in token_lists:
            counter.update(toks)
        words = sorted((w for w, c in counter.items() if c >= min_freq),
                       key=lambda w: (-counter[w], w))
        if max_size is not None:
            words = words[:max_size]
        return cls([PAD_TOKEN, UNK_TOKEN] + words)

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, tokens: Iterable[str]) -> list[int]:
        """Token -> chỉ số; từ không có trong vocab -> <unk>."""
        return [self.stoi.get(t, UNK_IDX) for t in tokens]

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.itos, f, ensure_ascii=False)

    @classmethod
    def load(cls, path: str | Path) -> "Vocab":
        with open(path, encoding="utf-8") as f:
            return cls(json.load(f))


def pad_sequences(seqs: Sequence[Sequence[int]], max_len: int,
                  pad_idx: int = PAD_IDX) -> tuple[np.ndarray, np.ndarray]:
    """Cắt/đệm cuối chuỗi về max_len. Trả về (ids [N, max_len], lengths [N]); câu rỗng có length 0."""
    ids = np.full((len(seqs), max_len), pad_idx, dtype=np.int64)
    lengths = np.zeros(len(seqs), dtype=np.int64)
    for i, seq in enumerate(seqs):
        seq = list(seq)[:max_len]
        ids[i, :len(seq)] = seq
        lengths[i] = len(seq)
    return ids, lengths


def texts_to_padded(texts: Iterable, tokenize: Callable[[str], list[str]], vocab: Vocab,
                    max_len: int) -> tuple[np.ndarray, np.ndarray]:
    """Câu thô -> (ids đã padding, lengths)."""
    return pad_sequences([vocab.encode(tokenize(t)) for t in texts], max_len)
