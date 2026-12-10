"""Đánh giá: tìm ngưỡng tối ưu F1 trên val, metric trên test, bảng tổng hợp và phân tích lỗi.

Mỗi phương pháp lưu điểm val/test vào results/scores/{dataset}__{method}.npz (save_scores);
build_summary đọc các file đó, chọn ngưỡng trên val, đo trên test, ghi results/summary.csv
và models/{dataset}/thresholds.json (dùng cho predict.py).
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, f1_score, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score)

from src.preprocessing import dataset_lang, get_path, get_tokenizer, split_paths

DATASETS = ("quora", "vi_faq")
METHODS = ("tfidf", "w2v_mean", "w2v_tfidf", "malstm")


# ----------------------------------------------------------------------------
# Lưu / đọc điểm
# ----------------------------------------------------------------------------
def scores_path(cfg: dict, dataset: str, method: str) -> Path:
    return get_path(cfg, "results_dir") / "scores" / f"{dataset}__{method}.npz"


def save_scores(cfg: dict, dataset: str, method: str, val_scores, test_scores) -> Path:
    """Lưu điểm tương đồng của tập val và test cho một phương pháp."""
    path = scores_path(cfg, dataset, method)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, val=np.asarray(val_scores, dtype=np.float64), test=np.asarray(test_scores, dtype=np.float64))
    return path


def load_scores(cfg: dict, dataset: str, method: str) -> tuple[np.ndarray, np.ndarray]:
    data = np.load(scores_path(cfg, dataset, method))
    return data["val"], data["test"]


def thresholds_path(cfg: dict, dataset: str) -> Path:
    return get_path(cfg, "models_dir") / dataset / "thresholds.json"


# ----------------------------------------------------------------------------
# Ngưỡng và metric
# ----------------------------------------------------------------------------
def find_best_threshold(y_true, scores) -> tuple[float, float]:
    """Ngưỡng cho F1 cao nhất (dự đoán 1 khi score >= ngưỡng). Trả về (ngưỡng, F1)."""
    y_true, scores = np.asarray(y_true), np.asarray(scores)
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    p, r = precision[:-1], recall[:-1]  # phần tử cuối không ứng với ngưỡng nào
    denom = p + r
    f1 = np.divide(2 * p * r, denom, out=np.zeros_like(denom), where=denom > 0)
    best = int(np.argmax(f1))
    return float(thresholds[best]), float(f1[best])


def threshold_for_precision(y_true, scores, target: float) -> tuple[float, float, float]:
    """Ngưỡng thấp nhất đạt precision >= target (giữ được nhiều recall nhất). Trả về (ngưỡng, precision, recall).

    Không ngưỡng nào đạt target thì trả về ngưỡng có precision cao nhất.
    """
    y_true, scores = np.asarray(y_true), np.asarray(scores)
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    p, r = precision[:-1], recall[:-1]
    ok = np.flatnonzero(p >= target)
    i = int(ok[0]) if len(ok) else int(np.argmax(p))
    return float(thresholds[i]), float(p[i]), float(r[i])


def compute_metrics(y_true, scores, threshold: float) -> dict[str, float]:
    """Accuracy, Precision, Recall, F1 (theo ngưỡng) và ROC-AUC (theo điểm)."""
    y_true, scores = np.asarray(y_true), np.asarray(scores)
    y_pred = (scores >= threshold).astype(int)
    auc = roc_auc_score(y_true, scores) if len(np.unique(y_true)) == 2 else float("nan")
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": auc,
    }


def load_split(cfg: dict, dataset: str, split: str) -> pd.DataFrame:
    return pd.read_csv(split_paths(cfg, dataset)[split])


# ----------------------------------------------------------------------------
# Bảng tổng hợp
# ----------------------------------------------------------------------------
def build_summary(cfg: dict, datasets=DATASETS, methods=METHODS) -> pd.DataFrame:
    """Chọn ngưỡng trên val, đo trên test cho mọi (dataset, method) đã có điểm; ghi summary.csv."""
    rows = []
    for dataset in datasets:
        val_df, test_df = load_split(cfg, dataset, "val"), load_split(cfg, dataset, "test")
        thresholds: dict[str, float] = {}
        for method in methods:
            if not scores_path(cfg, dataset, method).exists():
                warnings.warn(f"Chưa có điểm cho {dataset}/{method}; bỏ qua.")
                continue
            val_s, test_s = load_scores(cfg, dataset, method)
            if len(val_s) != len(val_df) or len(test_s) != len(test_df):
                raise ValueError(f"Số điểm của {dataset}/{method} không khớp dữ liệu; hãy chạy lại phương pháp này.")
            thr, val_f1 = find_best_threshold(val_df["label"], val_s)
            thresholds[method] = thr
            rows.append({"dataset": dataset, "method": method, "threshold": thr, "val_f1": val_f1,
                         **compute_metrics(test_df["label"], test_s, thr)})
        if thresholds:
            path = thresholds_path(cfg, dataset)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(thresholds, indent=2), encoding="utf-8")

    summary = pd.DataFrame(rows)
    out = get_path(cfg, "results_dir") / "summary.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out, index=False)
    return summary


# ----------------------------------------------------------------------------
# Phân tích lỗi
# ----------------------------------------------------------------------------
def _jaccard(a: list[str], b: list[str]) -> float:
    sa, sb = set(a), set(b)
    return len(sa & sb) / len(sa | sb) if (sa or sb) else 0.0


def describe_errors(fp: pd.DataFrame, fn: pd.DataFrame) -> str:
    """Một câu nhận xét kiểu lỗi, dựa trên độ trùng từ (Jaccard) của TOÀN BỘ FP/FN."""
    if fp.empty and fn.empty:
        return "Không có lỗi trên tập test."
    j_fp = fp["jaccard"].mean() if not fp.empty else float("nan")
    j_fn = fn["jaccard"].mean() if not fn.empty else float("nan")
    msg = f"Jaccard trung bình của FP = {j_fp:.2f}, của FN = {j_fn:.2f}"
    if not fp.empty and not fn.empty and j_fp > j_fn:
        msg += (": mô hình bám vào từ vựng bề mặt, câu dùng chung nhiều từ nhưng khác ý bị coi là trùng, "
                "còn câu cùng ý nhưng diễn đạt khác từ thì bị bỏ sót")
    elif not fp.empty and not fn.empty:
        msg += (": lỗi không chủ yếu do trùng từ, mô hình nhầm ở mức ngữ nghĩa "
                "(từ đồng nghĩa/khác chủ đề có vector gần nhau)")
    if "pair_type" in fp.columns and not fp.empty:
        n_hard = int((fp["pair_type"] == "hard_neg").sum())
        msg += f"; {n_hard}/{len(fp)} FP là hard negative"
    return msg + "."


def error_analysis(cfg: dict, dataset: str, method: str, n: int | None = None) -> dict:
    """Trả về 5 FP tự tin nhất (điểm cao nhất), 5 FN tệ nhất (điểm thấp nhất) và câu nhận xét.

    Đồng thời ghi toàn bộ FP/FN ra results/errors/{dataset}__{method}.csv.
    """
    n = n or cfg["evaluate"]["n_error_examples"]
    test_df = load_split(cfg, dataset, "test").copy()
    _, test_s = load_scores(cfg, dataset, method)
    thr = json.loads(thresholds_path(cfg, dataset).read_text(encoding="utf-8"))[method]
    tokenize = get_tokenizer(dataset_lang(dataset), cfg)

    test_df["score"] = test_s
    test_df["pred"] = (test_s >= thr).astype(int)
    errors = test_df[test_df["pred"] != test_df["label"]].copy()
    errors["jaccard"] = [_jaccard(tokenize(a), tokenize(b)) for a, b in zip(errors["q1"], errors["q2"])]
    fp = errors[errors["label"] == 0].sort_values("score", ascending=False)
    fn = errors[errors["label"] == 1].sort_values("score", ascending=True)

    out = get_path(cfg, "results_dir") / "errors" / f"{dataset}__{method}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    errors.assign(error_type=np.where(errors["label"] == 0, "FP", "FN")).to_csv(out, index=False)

    cols = [c for c in ("q1", "q2", "score", "pair_type") if c in test_df.columns]
    return {"threshold": thr, "n_fp": len(fp), "n_fn": len(fn),
            "fp": fp[cols].head(n), "fn": fn[cols].head(n), "comment": describe_errors(fp, fn)}


def print_error_report(cfg: dict, dataset: str, method: str) -> None:
    """In phân tích lỗi của một phương pháp trên một bộ dữ liệu."""
    rep = error_analysis(cfg, dataset, method)
    print(f"=== {dataset} / {method} | ngưỡng = {rep['threshold']:.4f} | "
          f"FP = {rep['n_fp']}, FN = {rep['n_fn']} ===")
    for name in ("fp", "fn"):
        print(f"--- {name.upper()} ---")
        for _, r in rep[name].iterrows():
            extra = f" [{r['pair_type']}]" if "pair_type" in r else ""
            print(f"  ({r['score']:.3f}){extra} {r['q1']}  ||  {r['q2']}")
    print("Nhận xét:", rep["comment"], "\n")
