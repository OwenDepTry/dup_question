"""Word2Vec: vector câu = trung bình (mean) hoặc trung bình có trọng số TF-IDF; độ tương đồng = cosine.

OOV: từ không có trong Word2Vec bị bỏ qua; câu không còn từ nào -> vector 0 (cosine = 0).
"""
from __future__ import annotations

import pickle
import zlib
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from gensim.models import KeyedVectors, Word2Vec
from sklearn.feature_extraction.text import TfidfVectorizer

from src.preprocessing import get_path, get_tokenizer, set_seed
from src.tfidf_model import cosine_rows

_KV_CACHE: dict[str, KeyedVectors] = {}


def stable_hash(text: str) -> int:
    """Hàm hash cố định (không phụ thuộc PYTHONHASHSEED) để Word2Vec lặp lại được."""
    return zlib.crc32(text.encode("utf-8"))


def load_en_vectors(name: str) -> KeyedVectors:
    """Nạp Word2Vec tiếng Anh qua gensim.downloader (lần đầu tải ~1.6GB, cần ~4GB RAM)."""
    key = f"en::{name}"
    if key not in _KV_CACHE:
        import gensim.downloader as api
        _KV_CACHE[key] = api.load(name)
    return _KV_CACHE[key]


def load_kv_file(path: str | Path) -> KeyedVectors:
    """Nạp vector từ file: .kv/.model (gensim), .bin (word2vec nhị phân), .txt/.vec (dạng text)."""
    path = Path(path)
    key = f"file::{path.resolve()}"
    if key in _KV_CACHE:
        return _KV_CACHE[key]
    suffix = path.suffix.lower()
    if suffix == ".kv":
        kv = KeyedVectors.load(str(path))
    elif suffix == ".model":
        kv = Word2Vec.load(str(path)).wv
    elif suffix == ".bin":
        kv = KeyedVectors.load_word2vec_format(str(path), binary=True)
    elif suffix in {".txt", ".vec"}:
        kv = KeyedVectors.load_word2vec_format(str(path), binary=False)
    else:
        raise ValueError(f"Định dạng vector không hỗ trợ: {path}")
    _KV_CACHE[key] = kv
    return kv


def train_vi_w2v(token_lists: list[list[str]], cfg: dict) -> KeyedVectors:
    """Huấn luyện Word2Vec tiếng Việt trên corpus câu hỏi tập train."""
    wcfg = cfg["w2v"]
    set_seed(cfg["seed"])
    model = Word2Vec(
        sentences=token_lists, vector_size=wcfg["vi_vector_size"], window=wcfg["vi_window"],
        min_count=wcfg["vi_min_count"], sg=wcfg["vi_sg"], epochs=wcfg["vi_epochs"],
        workers=wcfg["vi_workers"], seed=cfg["seed"], hashfxn=stable_hash,
    )
    return model.wv


def vi_w2v_path(cfg: dict) -> Path:
    return get_path(cfg, "models_dir") / "vi_faq" / "w2v_vi.kv"


def get_vectors(dataset: str, cfg: dict, retrain: bool = False) -> KeyedVectors:
    """Lấy KeyedVectors cho bộ dữ liệu.

    - quora: word2vec-google-news-300 qua gensim.downloader.
    - vi_faq: file pretrained (paths.vi_w2v_pretrained) nếu có; ngược lại huấn luyện trên câu hỏi
      tập train (data/processed/vi_faq_questions_train.csv) và lưu vào models/vi_faq/w2v_vi.kv.
    """
    if dataset == "quora":
        return load_en_vectors(cfg["w2v"]["en_pretrained_name"])
    if dataset != "vi_faq":
        raise ValueError(f"Bộ dữ liệu không hỗ trợ: {dataset!r}")

    pretrained = get_path(cfg, "vi_w2v_pretrained")
    if pretrained is not None:
        return load_kv_file(pretrained)

    out = vi_w2v_path(cfg)
    if out.exists() and not retrain:
        return load_kv_file(out)
    corpus_csv = get_path(cfg, "processed_dir") / "vi_faq_questions_train.csv"
    questions = pd.read_csv(corpus_csv)["question"].tolist()
    tokenize = get_tokenizer("vi", cfg)
    kv = train_vi_w2v([tokenize(q) for q in questions], cfg)
    out.parent.mkdir(parents=True, exist_ok=True)
    kv.save(str(out))
    _KV_CACHE[f"file::{out.resolve()}"] = kv
    return kv


class W2VSimilarity:
    """Vector câu từ Word2Vec. mode='mean' hoặc 'tfidf' (trọng số = TF-IDF của từ trong câu)."""

    def __init__(self, kv: KeyedVectors, lang: str, mode: str, cfg: dict):
        if mode not in {"mean", "tfidf"}:
            raise ValueError("mode phải là 'mean' hoặc 'tfidf'")
        self.kv, self.lang, self.mode = kv, lang, mode
        self.vi_backend = cfg.get("preprocessing", {}).get("vi_tokenizer", "pyvi")
        self.idf: dict[str, float] = {}
        self.max_idf = 1.0
        self._tokenize = None

    @property
    def tokenize(self):
        if self._tokenize is None:
            self._tokenize = get_tokenizer(self.lang, {"preprocessing": {"vi_tokenizer": self.vi_backend}})
        return self._tokenize

    def fit(self, texts: Iterable[str]) -> "W2VSimilarity":
        """Chỉ cần cho mode='tfidf': học IDF (unigram) trên câu hỏi tập train."""
        if self.mode == "tfidf":
            vec = TfidfVectorizer(tokenizer=str.split, lowercase=False, token_pattern=None)
            vec.fit([" ".join(self.tokenize(t)) for t in texts])
            self.idf = dict(zip(vec.get_feature_names_out(), vec.idf_.astype(float)))
            self.max_idf = float(vec.idf_.max())
        return self

    def sentence_vector(self, tokens: list[str]) -> np.ndarray:
        """Vector một câu. Từ OOV bị bỏ qua; không còn từ nào -> vector 0.

        mode='tfidf': mỗi lần xuất hiện của từ có trọng số = IDF, nên tổng trọng số của một từ = TF x IDF.
        Từ có trong Word2Vec nhưng chưa gặp ở train nhận IDF lớn nhất (coi như từ hiếm).
        """
        in_vocab = [t for t in tokens if t in self.kv.key_to_index]
        if not in_vocab:
            return np.zeros(self.kv.vector_size, dtype=np.float32)
        vecs = np.stack([self.kv[t] for t in in_vocab])
        if self.mode == "mean":
            return vecs.mean(axis=0)
        weights = np.array([self.idf.get(t, self.max_idf) for t in in_vocab], dtype=np.float32)
        return (weights[:, None] * vecs).sum(axis=0) / weights.sum()

    def embed(self, texts: Iterable[str]) -> np.ndarray:
        return np.stack([self.sentence_vector(self.tokenize(t)) for t in texts])

    def score(self, q1s: Iterable[str], q2s: Iterable[str]) -> np.ndarray:
        """Cosine giữa vector câu, nằm trong [-1, 1]."""
        return cosine_rows(self.embed(q1s).astype(np.float64), self.embed(q2s).astype(np.float64))

    def save(self, path: str | Path) -> None:
        """Lưu phần học được (IDF), không lưu KeyedVectors."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        state = {"lang": self.lang, "mode": self.mode, "vi_backend": self.vi_backend,
                 "idf": self.idf, "max_idf": self.max_idf}
        with open(path, "wb") as f:
            pickle.dump(state, f)

    @classmethod
    def load(cls, path: str | Path, kv: KeyedVectors) -> "W2VSimilarity":
        with open(path, "rb") as f:
            state = pickle.load(f)
        obj = cls(kv, state["lang"], state["mode"], {"preprocessing": {"vi_tokenizer": state["vi_backend"]}})
        obj.idf, obj.max_idf = state["idf"], state["max_idf"]
        return obj
