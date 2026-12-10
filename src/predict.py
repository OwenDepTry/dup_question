"""Dự đoán cho một cặp câu: predict(q1, q2, method, lang) -> (score, label).

Cần chạy trước notebook 02–04 để có mô hình trong models/{dataset}/ và ngưỡng trong thresholds.json.
lang 'en' dùng mô hình Quora, 'vi' dùng mô hình FAQ tiếng Việt.

models_dir chọn thư mục mô hình khác models/ gốc, ví dụ mô hình chính thức của notebook 11:
    predict(q1, q2, method="malstm", lang="vi", models_dir="models/final/combined")
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from src.evaluate import METHODS, thresholds_path
from src.preprocessing import get_path, get_tokenizer, load_config

LANG_TO_DATASET = {"en": "quora", "vi": "vi_faq"}
_DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "config.yaml"


@lru_cache(maxsize=None)
def _cfg(config_path: str, models_dir: str | None = None) -> dict:
    cfg = load_config(config_path)
    if models_dir is not None:
        cfg["paths"]["models_dir"] = models_dir
    return cfg


@lru_cache(maxsize=None)
def _threshold(config_path: str, dataset: str, method: str, models_dir: str | None = None) -> float:
    path = thresholds_path(_cfg(config_path, models_dir), dataset)
    if not path.exists():
        raise FileNotFoundError(f"Chưa có {path}; hãy chạy notebooks/04_evaluate.ipynb trước.")
    thresholds = json.loads(path.read_text(encoding="utf-8"))
    if method not in thresholds:
        raise KeyError(f"Chưa có ngưỡng cho {dataset}/{method}.")
    return float(thresholds[method])


@lru_cache(maxsize=None)
def _scorer(config_path: str, dataset: str, method: str, models_dir: str | None = None):
    """Tạo hàm chấm điểm (q1, q2) -> float cho phương pháp; được cache để chỉ nạp mô hình một lần."""
    cfg = _cfg(config_path, models_dir)
    mdir = get_path(cfg, "models_dir") / dataset
    if method == "tfidf":
        from src.tfidf_model import TfidfSimilarity
        model = TfidfSimilarity.load(mdir / "tfidf.pkl")
        return lambda a, b: float(model.score([a], [b])[0])
    if method in {"w2v_mean", "w2v_tfidf"}:
        from src.w2v_model import W2VSimilarity, get_vectors
        model = W2VSimilarity.load(mdir / f"{method}.pkl", get_vectors(dataset, cfg))
        return lambda a, b: float(model.score([a], [b])[0])
    if method == "malstm":
        from src.train_malstm import load_malstm, score_pairs
        model, vocab, ckpt = load_malstm(cfg, dataset)
        tokenize = get_tokenizer(ckpt["lang"], cfg)
        return lambda a, b: float(score_pairs(model, vocab, [a], [b], tokenize, ckpt["max_len"])[0])
    raise ValueError(f"Phương pháp không hỗ trợ: {method!r}; chọn một trong {METHODS}")


def predict(q1: str, q2: str, method: str = "malstm", lang: str = "en",
            config_path: str | Path = _DEFAULT_CONFIG, models_dir: str | Path | None = None) -> tuple[float, int]:
    """Trả về (điểm tương đồng, nhãn 0/1) với ngưỡng đã chọn trên tập val."""
    if lang not in LANG_TO_DATASET:
        raise ValueError("lang phải là 'en' hoặc 'vi'")
    dataset = LANG_TO_DATASET[lang]
    config_path = str(Path(config_path).resolve())
    mdir = None if models_dir is None else str(models_dir)
    score = _scorer(config_path, dataset, method, mdir)(q1, q2)
    return score, int(score >= _threshold(config_path, dataset, method, mdir))
