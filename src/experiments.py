"""Hàm dùng chung cho các notebook thí nghiệm trên FAQ tiếng Việt (notebook 09 trở đi).

Mỗi thí nghiệm dùng một bản sao config ghi model/kết quả vào thư mục riêng, nên không ghi đè kết quả gốc.
Notebook 06–08 được giữ nguyên như bản ghi của các lần chạy trước; chúng có bản sao riêng của các hàm này.
"""
from __future__ import annotations

import copy
import glob
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.evaluate import build_summary, load_scores, load_split, save_scores
from src.preprocessing import strip_accents
from src.tfidf_model import TfidfSimilarity, unique_questions
from src.train_malstm import score_split, train_malstm
from src.w2v_model import W2VSimilarity, get_vectors

DS = "vi_faq"

# Các cấu hình MaLSTM đã thử ở lần chạy 3–4 (tùy chọn trong mục malstm của config)
COMBINED = {"select_by": "val_auc", "augment_no_accent": True, "pooling": "max"}
MALSTM_PRESETS: dict[str, dict] = {
    "base": {},
    "max_pool": {"select_by": "val_auc", "pooling": "max"},
    "combined": dict(COMBINED),
    "bilstm_combined": {**COMBINED, "bidirectional": True},
}


def find_phow2v(root: Path) -> str | None:
    """Tìm file PhoW2V word-level trong data/raw (kể cả thư mục con); None nếu không có."""
    cands = sorted(p for p in glob.glob(str(Path(root) / "data" / "raw" / "**" / "word2vec_vi_words*"), recursive=True)
                   if p.lower().endswith((".txt", ".vec", ".bin", ".kv")))
    return cands[0] if cands else None


def make_cfg(base_cfg: dict, exp_root: str, sub: str, seed: int, malstm_opts: dict | None = None,
             vi_w2v_pretrained: str | None = None, processed_dir: str | None = None) -> dict:
    """Bản sao config: model vào models/<exp_root>/<sub>/, kết quả vào results/<exp_root>/<sub>/."""
    cfg = copy.deepcopy(base_cfg)
    cfg["seed"] = seed
    cfg["malstm"].update(malstm_opts or {})
    cfg["paths"]["vi_w2v_pretrained"] = vi_w2v_pretrained
    cfg["paths"]["models_dir"] = f"models/{exp_root}/{sub}"
    cfg["paths"]["results_dir"] = f"results/{exp_root}/{sub}"
    if processed_dir is not None:
        cfg["paths"]["processed_dir"] = processed_dir
    return cfg


def no_accent_mask(df: pd.DataFrame) -> np.ndarray:
    """True ở các cặp có ít nhất một câu hỏi không dấu."""
    return np.array([strip_accents(a) == a or strip_accents(b) == b for a, b in zip(df["q1"], df["q2"])], dtype=bool)


def _auc_subset(y: np.ndarray, s: np.ndarray, mask: np.ndarray) -> float:
    return float(roc_auc_score(y[mask], s[mask])) if mask.any() and len(np.unique(y[mask])) == 2 else float("nan")


def run_malstm(cfg: dict, verbose: bool = True) -> dict:
    """Train MaLSTM theo cfg, lưu điểm val/test, trả về một dòng kết quả test (kèm AUC trên cặp không dấu)."""
    kv = get_vectors(DS, cfg, retrain=cfg["paths"]["vi_w2v_pretrained"] is None)
    test_df = load_split(cfg, DS, "test")
    y = test_df["label"].to_numpy()
    start = time.time()
    info = train_malstm(cfg, DS, kv)
    val_s, test_s = score_split(cfg, DS, "val"), score_split(cfg, DS, "test")
    save_scores(cfg, DS, "malstm", val_s, test_s)
    row = build_summary(cfg, datasets=(DS,), methods=("malstm",)).iloc[0].to_dict()
    row.update(best_epoch=info["best_epoch"], epochs_run=len(info["history"]), val_auc=info["best_val_auc"],
               auc_no_accent=_auc_subset(y, test_s, no_accent_mask(test_df)), train_seconds=time.time() - start)
    if verbose:
        print(f"-> test AUC {row['roc_auc']:.4f} | F1 {row['f1']:.4f} | AUC không dấu {row['auc_no_accent']:.4f} | "
              f"val AUC {row['val_auc']:.4f} | epoch tốt nhất {row['best_epoch']}/{row['epochs_run']} | "
              f"{row['train_seconds']:.0f}s\n")
    return row


def run_baselines(cfg: dict, methods: tuple[str, ...] = ("tfidf", "w2v_tfidf")) -> list[dict]:
    """TF-IDF và/hoặc Word2Vec (mean, tfidf) trên các tập của cfg; trả về các dòng kết quả test."""
    train_df, val_df, test_df = (load_split(cfg, DS, s) for s in ("train", "val", "test"))
    y = test_df["label"].to_numpy()
    mask = no_accent_mask(test_df)
    train_q = unique_questions(train_df["q1"], train_df["q2"])
    kv = None
    for method in methods:
        if method == "tfidf":
            model = TfidfSimilarity("vi", cfg)
        elif method in ("w2v_mean", "w2v_tfidf"):
            kv = kv or get_vectors(DS, cfg, retrain=cfg["paths"]["vi_w2v_pretrained"] is None)
            model = W2VSimilarity(kv, "vi", method.split("_", 1)[1], cfg)
        else:
            raise ValueError(f"Phương pháp không hỗ trợ: {method!r}")
        model.fit(train_q)
        save_scores(cfg, DS, method, model.score(val_df["q1"], val_df["q2"]), model.score(test_df["q1"], test_df["q2"]))
    rows = []
    for r in build_summary(cfg, datasets=(DS,), methods=methods).to_dict("records"):
        _, test_s = load_scores(cfg, DS, r["method"])
        rows.append({**r, "auc_no_accent": _auc_subset(y, test_s, mask)})
    return rows


def mean_std(df: pd.DataFrame, by: str, metrics: list[str]) -> pd.DataFrame:
    """Trung bình và độ lệch chuẩn (ddof=1) của các chỉ số theo nhóm, giữ thứ tự xuất hiện."""
    agg = df.groupby(by, sort=False)[metrics].agg(["mean", "std"])
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    return agg


def format_mean_std(agg: pd.DataFrame, metrics: list[str], digits: int = 4) -> pd.DataFrame:
    """Bảng hiển thị dạng 'mean ± std'."""
    return pd.DataFrame({m: [f"{agg.loc[i, m + '_mean']:.{digits}f} ± {agg.loc[i, m + '_std']:.{digits}f}"
                             for i in agg.index] for m in metrics}, index=agg.index)


def paired_diff(df: pd.DataFrame, unit: str, by: str, metric: str, ref: str) -> pd.DataFrame:
    """Hiệu số metric của mỗi nhóm so với nhóm ref trên cùng đơn vị (seed hoặc fold)."""
    piv = df.pivot(index=unit, columns=by, values=metric)
    d = piv.sub(piv[ref], axis=0)
    order = [c for c in df[by].drop_duplicates() if c != ref]
    return pd.DataFrame({"delta_mean": d.mean(), "delta_min": d.min(), "delta_max": d.max(),
                         f"{unit}s_better": (d > 0).sum(), f"n_{unit}s": d.notna().sum()}).loc[order]
