"""Baseline TF-IDF + Cosine Similarity."""
from __future__ import annotations

import pickle
from pathlib import Path
from typing import Iterable

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from src.preprocessing import get_tokenizer


def unique_questions(*columns: Iterable[str]) -> list[str]:
    """Gộp các cột câu hỏi, bỏ trùng, giữ thứ tự xuất hiện (để fit không bị lệch theo câu lặp)."""
    seen: dict[str, None] = {}
    for col in columns:
        for q in col:
            seen.setdefault(q, None)
    return list(seen)


def cosine_rows(a, b) -> np.ndarray:
    """Cosine giữa từng hàng tương ứng của a và b (dense hoặc sparse). Hàng toàn 0 -> cosine 0."""
    if hasattr(a, "multiply"):  # sparse
        dot = np.asarray(a.multiply(b).sum(axis=1)).ravel()
        na = np.sqrt(np.asarray(a.multiply(a).sum(axis=1)).ravel())
        nb = np.sqrt(np.asarray(b.multiply(b).sum(axis=1)).ravel())
    else:
        dot = np.einsum("ij,ij->i", a, b)
        na = np.linalg.norm(a, axis=1)
        nb = np.linalg.norm(b, axis=1)
    denom = na * nb
    return np.divide(dot, denom, out=np.zeros_like(dot, dtype=np.float64), where=denom > 0)


class TfidfSimilarity:
    """Biểu diễn câu bằng vector TF-IDF, độ tương đồng = cosine."""

    def __init__(self, lang: str, cfg: dict):
        self.lang = lang
        self.vi_backend = cfg.get("preprocessing", {}).get("vi_tokenizer", "pyvi")
        tcfg = cfg["tfidf"]
        # Văn bản được tách từ trước rồi nối bằng khoảng trắng -> tokenizer=str.split
        self.vectorizer = TfidfVectorizer(
            tokenizer=str.split, lowercase=False, token_pattern=None,
            ngram_range=tuple(tcfg["ngram_range"]), min_df=tcfg["min_df"], max_df=tcfg["max_df"],
            sublinear_tf=tcfg["sublinear_tf"],
        )
        self._tokenize = None

    @property
    def tokenize(self):
        if self._tokenize is None:
            self._tokenize = get_tokenizer(self.lang, {"preprocessing": {"vi_tokenizer": self.vi_backend}})
        return self._tokenize

    def _prep(self, texts: Iterable[str]) -> list[str]:
        return [" ".join(self.tokenize(t)) for t in texts]

    def fit(self, texts: Iterable[str]) -> "TfidfSimilarity":
        """Fit TF-IDF trên câu hỏi tập train."""
        self.vectorizer.fit(self._prep(texts))
        return self

    def transform(self, texts: Iterable[str]):
        return self.vectorizer.transform(self._prep(texts))

    def score(self, q1s: Iterable[str], q2s: Iterable[str]) -> np.ndarray:
        """Cosine TF-IDF cho từng cặp, nằm trong [0, 1]."""
        return cosine_rows(self.transform(q1s), self.transform(q2s))

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        state = {"lang": self.lang, "vi_backend": self.vi_backend, "vectorizer": self.vectorizer}
        with open(path, "wb") as f:
            pickle.dump(state, f)

    @classmethod
    def load(cls, path: str | Path) -> "TfidfSimilarity":
        with open(path, "rb") as f:
            state = pickle.load(f)
        obj = cls.__new__(cls)
        obj.lang, obj.vi_backend = state["lang"], state["vi_backend"]
        obj.vectorizer, obj._tokenize = state["vectorizer"], None
        return obj
