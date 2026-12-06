"""Quora Question Pairs: tải (qua Kaggle CLI nếu chưa có), làm sạch, lấy mẫu và chia stratified 80/10/10.

Gọi từ notebooks/01_prepare_data.ipynb: prepare_quora(cfg).
Đầu ra: data/processed/quora_{train,val,test}.csv với các cột id, qid1, qid2, q1, q2, label.
"""
from __future__ import annotations

import shutil
import subprocess
import zipfile
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.preprocessing import get_path, set_seed, split_paths

REQUIRED_COLS = ["id", "qid1", "qid2", "question1", "question2", "is_duplicate"]


def ensure_quora_csv(csv_path: Path, competition: str) -> Path:
    """Đảm bảo có train.csv. Nếu thiếu, tải bằng Kaggle CLI (cần ~/.kaggle/kaggle.json và đã chấp nhận luật cuộc thi)."""
    if csv_path.exists():
        return csv_path
    if shutil.which("kaggle") is None:
        raise FileNotFoundError(
            f"Không thấy {csv_path}. Hãy tải train.csv từ Kaggle ({competition}) và đặt vào đường dẫn trên, "
            "hoặc cài Kaggle CLI + kaggle.json để tải tự động."
        )
    out_dir = csv_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["kaggle", "competitions", "download", "-c", competition,
                    "-f", "train.csv.zip", "-p", str(out_dir)], check=True)
    # Kaggle có thể bọc thêm một lớp zip -> giải nén lặp tới khi có train.csv
    for _ in range(3):
        if (out_dir / "train.csv").exists():
            break
        for zf_path in sorted(out_dir.glob("train.csv*.zip")):
            with zipfile.ZipFile(zf_path) as zf:
                zf.extractall(out_dir)
            zf_path.unlink()
    extracted = out_dir / "train.csv"
    if not extracted.exists():
        raise FileNotFoundError(f"Tải xong nhưng không tìm thấy train.csv trong {out_dir}")
    if extracted.resolve() != csv_path.resolve():
        extracted.rename(csv_path)
    return csv_path


def load_and_clean(csv_path: Path) -> pd.DataFrame:
    """Đọc train.csv, bỏ dòng NaN/rỗng, đổi tên cột về schema chung (q1, q2, label)."""
    df = pd.read_csv(csv_path)
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Thiếu cột {missing} trong {csv_path}")
    df = df[REQUIRED_COLS].dropna(subset=["question1", "question2", "is_duplicate"])
    df = df.rename(columns={"question1": "q1", "question2": "q2", "is_duplicate": "label"})
    df["q1"] = df["q1"].astype(str).str.strip()
    df["q2"] = df["q2"].astype(str).str.strip()
    df = df[(df["q1"] != "") & (df["q2"] != "")]  # câu chỉ có khoảng trắng coi như thiếu
    df["label"] = df["label"].astype(int)
    return df.reset_index(drop=True)


def stratified_sample(df: pd.DataFrame, sample_size: int | None, seed: int) -> pd.DataFrame:
    """Lấy mẫu stratified theo nhãn để chạy nhanh; None hoặc lớn hơn dữ liệu -> giữ nguyên."""
    if sample_size is None or sample_size >= len(df):
        return df
    sampled, _ = train_test_split(df, train_size=sample_size, stratify=df["label"], random_state=seed)
    return sampled.reset_index(drop=True)


def split_stratified(df: pd.DataFrame, val_ratio: float, test_ratio: float,
                     seed: int) -> dict[str, pd.DataFrame]:
    """Chia train/val/test giữ nguyên tỉ lệ nhãn."""
    holdout = val_ratio + test_ratio
    train_df, tmp_df = train_test_split(df, test_size=holdout, stratify=df["label"], random_state=seed)
    val_df, test_df = train_test_split(tmp_df, test_size=test_ratio / holdout,
                                       stratify=tmp_df["label"], random_state=seed)
    return {"train": train_df.reset_index(drop=True),
            "val": val_df.reset_index(drop=True),
            "test": test_df.reset_index(drop=True)}


def prepare_quora(cfg: dict, sample_size: int | None = None) -> dict[str, pd.DataFrame]:
    """Toàn bộ pipeline Quora; ghi CSV ra data/processed và trả về dict các tập."""
    seed = cfg["seed"]
    qcfg = cfg["quora"]
    set_seed(seed)
    csv_path = ensure_quora_csv(get_path(cfg, "quora_csv"), qcfg["kaggle_competition"])
    df = load_and_clean(csv_path)
    n_clean = len(df)
    size = sample_size if sample_size is not None else qcfg.get("sample_size")
    df = stratified_sample(df, size, seed)
    splits = split_stratified(df, qcfg["val_ratio"], qcfg["test_ratio"], seed)

    paths = split_paths(cfg, "quora")
    paths["train"].parent.mkdir(parents=True, exist_ok=True)
    print(f"[quora] sau làm sạch: {n_clean} cặp; sử dụng: {len(df)} cặp")
    for name, part in splits.items():
        part.to_csv(paths[name], index=False)
        print(f"[quora] {name:5s}: {len(part):7d} cặp | tỉ lệ trùng = {part['label'].mean():.3f} -> {paths[name]}")
    return splits
