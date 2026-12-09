"""Huấn luyện MaLSTM: vocab từ train, embedding từ Word2Vec, hoán đổi (q1, q2), BCE, Adam + clipping,
early stopping, lưu checkpoint tốt nhất vào models/{dataset}/malstm_best.pt.

Tùy chọn trong config (mục malstm), mặc định giữ đúng MaLSTM gốc:
  select_by: val_loss | val_auc     tiêu chí chọn checkpoint và early stopping (mặc định val_loss)
  augment_no_accent: false          thêm một bản không dấu của mỗi cặp train (bỏ dấu q1, q2 hoặc cả hai)
  bidirectional: false              dùng BiLSTM
  pooling: last | max | mean        cách lấy vector câu từ các hidden state (mặc định last)
  dropout: 0.0                      dropout trên embedding
  accent_fallback: false            từ không dấu không có trong Word2Vec mượn vector của dạng có dấu
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

from src.evaluate import load_split
from src.malstm import MaLSTM, build_embedding_matrix
from src.preprocessing import (Vocab, dataset_lang, get_path, get_tokenizer, pad_sequences,
                               set_seed, strip_accents)

EPS = 1e-7


def model_dir(cfg: dict, dataset: str) -> Path:
    return get_path(cfg, "models_dir") / dataset


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def encode_pairs(q1s, q2s, tokenize, vocab: Vocab, max_len: int) -> list[torch.Tensor]:
    """Câu thô -> [ids1, len1, ids2, len2] dạng tensor."""
    ids1, len1 = pad_sequences([vocab.encode(tokenize(q)) for q in q1s], max_len)
    ids2, len2 = pad_sequences([vocab.encode(tokenize(q)) for q in q2s], max_len)
    return [torch.from_numpy(a) for a in (ids1, len1, ids2, len2)]


def augment_no_accent(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Thêm một bản không dấu cho mỗi cặp: ngẫu nhiên bỏ dấu q1, q2 hoặc cả hai (nhãn giữ nguyên)."""
    rng = np.random.default_rng(seed)
    choice = rng.integers(0, 3, size=len(df))  # 0: q1, 1: q2, 2: cả hai
    aug = df.copy()
    aug["q1"] = [strip_accents(q) if c in (0, 2) else q for q, c in zip(aug["q1"], choice)]
    aug["q2"] = [strip_accents(q) if c in (1, 2) else q for q, c in zip(aug["q2"], choice)]
    return pd.concat([df, aug], ignore_index=True)


def _run_epoch(model, loader, device, optimizer=None, grad_clip: float | None = None):
    """Một epoch train (khi có optimizer) hoặc đánh giá.

    Trả về (loss trung bình, accuracy @0.5, AUC). AUC chỉ tính khi đánh giá (khi train trả về nan).
    """
    training = optimizer is not None
    model.train(training)
    total_loss, correct, count = 0.0, 0, 0
    sims, ys = [], []
    with torch.set_grad_enabled(training):
        for ids1, len1, ids2, len2, y in loader:
            ids1, ids2, y = ids1.to(device), ids2.to(device), y.to(device)
            sim = model(ids1, len1, ids2, len2)
            loss = F.binary_cross_entropy(sim.clamp(EPS, 1 - EPS), y)
            if training:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
            else:
                sims.append(sim.detach().cpu().numpy())
                ys.append(y.cpu().numpy())
            total_loss += loss.item() * len(y)
            correct += ((sim >= 0.5).float() == y).sum().item()
            count += len(y)
    auc = float("nan")
    if not training:
        y_all = np.concatenate(ys)
        if len(np.unique(y_all)) == 2:
            auc = float(roc_auc_score(y_all, np.concatenate(sims)))
    return total_loss / count, correct / count, auc


def train_malstm(cfg: dict, dataset: str, kv) -> dict:
    """Huấn luyện MaLSTM trên một bộ dữ liệu; trả về lịch sử loss/accuracy/AUC theo epoch."""
    mcfg, seed = cfg["malstm"], cfg["seed"]
    select_by = mcfg.get("select_by", "val_loss")
    if select_by not in ("val_loss", "val_auc"):
        raise ValueError("malstm.select_by phải là 'val_loss' hoặc 'val_auc'")
    set_seed(seed)
    device = get_device()
    tokenize = get_tokenizer(dataset_lang(dataset), cfg)
    train_df, val_df = load_split(cfg, dataset, "train"), load_split(cfg, dataset, "val")
    if mcfg.get("augment_no_accent", False):
        train_df = augment_no_accent(train_df, seed)

    # Vocabulary chỉ từ tập train (gồm cả bản không dấu nếu có tăng cường)
    train_tokens = [tokenize(q) for q in list(train_df["q1"]) + list(train_df["q2"])]
    vocab = Vocab.build(train_tokens, cfg["preprocessing"]["min_freq"], cfg["preprocessing"]["max_vocab_size"])
    out_dir = model_dir(cfg, dataset)
    out_dir.mkdir(parents=True, exist_ok=True)
    vocab.save(out_dir / "malstm_vocab.json")

    emb, coverage = build_embedding_matrix(vocab, kv, mcfg["oov_init_std"], seed,
                                           accent_fallback=mcfg.get("accent_fallback", False))
    print(f"[{dataset}] vocab = {len(vocab)}, có trong Word2Vec = {coverage:.1%}, thiết bị = {device}")

    max_len = mcfg["max_len"]
    tr = encode_pairs(train_df["q1"], train_df["q2"], tokenize, vocab, max_len)
    y_tr = torch.tensor(train_df["label"].to_numpy(), dtype=torch.float32)
    if mcfg["swap_augment"]:  # thêm bản hoán đổi (q2, q1) để mô hình đối xứng
        ids1, len1, ids2, len2 = tr
        tr = [torch.cat([ids1, ids2]), torch.cat([len1, len2]), torch.cat([ids2, ids1]), torch.cat([len2, len1])]
        y_tr = torch.cat([y_tr, y_tr])
    va = encode_pairs(val_df["q1"], val_df["q2"], tokenize, vocab, max_len)
    y_va = torch.tensor(val_df["label"].to_numpy(), dtype=torch.float32)

    gen = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(TensorDataset(*tr, y_tr), batch_size=mcfg["batch_size"], shuffle=True,
                              generator=gen, num_workers=mcfg["num_workers"])
    val_loader = DataLoader(TensorDataset(*va, y_va), batch_size=mcfg["batch_size"] * 4, shuffle=False,
                            num_workers=mcfg["num_workers"])

    arch = {"bidirectional": bool(mcfg.get("bidirectional", False)), "pooling": mcfg.get("pooling", "last"),
            "dropout": float(mcfg.get("dropout", 0.0))}
    model = MaLSTM(emb, mcfg["hidden_size"], mcfg["freeze_embedding"], **arch).to(device)
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=mcfg["lr"])

    ckpt_path = out_dir / "malstm_best.pt"
    best, bad_epochs, best_epoch = None, 0, 0
    history: list[dict] = []
    for epoch in range(1, mcfg["epochs"] + 1):
        start = time.time()
        tr_loss, tr_acc, _ = _run_epoch(model, train_loader, device, optimizer, mcfg["grad_clip"])
        va_loss, va_acc, va_auc = _run_epoch(model, val_loader, device)
        history.append({"epoch": epoch, "train_loss": tr_loss, "train_acc": tr_acc,
                        "val_loss": va_loss, "val_acc": va_acc, "val_auc": va_auc})
        score = -va_loss if select_by == "val_loss" else va_auc
        improved = best is None or score > best
        print(f"[{dataset}] epoch {epoch:2d} | train {tr_loss:.4f}/{tr_acc:.3f} | "
              f"val {va_loss:.4f}/{va_acc:.3f} auc {va_auc:.4f} | {time.time() - start:.0f}s" + ("  *" if improved else ""))
        if improved:
            best, bad_epochs, best_epoch = score, 0, epoch
            torch.save({"state_dict": model.state_dict(), "vocab_size": len(vocab), "emb_dim": emb.shape[1],
                        "hidden_size": mcfg["hidden_size"], "max_len": max_len, **arch,
                        "lang": dataset_lang(dataset), "epoch": epoch, "val_loss": va_loss, "val_auc": va_auc},
                       ckpt_path)
        else:
            bad_epochs += 1
            if bad_epochs >= mcfg["patience"]:
                print(f"[{dataset}] early stopping tại epoch {epoch} (tốt nhất: epoch {best_epoch}, theo {select_by})")
                break

    (out_dir / "malstm_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    best_row = history[best_epoch - 1]
    return {"history": history, "best_epoch": best_epoch, "best_val_loss": best_row["val_loss"],
            "best_val_auc": best_row["val_auc"], "checkpoint": str(ckpt_path)}


def load_malstm(cfg: dict, dataset: str, device: torch.device | None = None) -> tuple[MaLSTM, Vocab, dict]:
    """Nạp checkpoint tốt nhất và vocabulary (tương thích checkpoint cũ không có thông tin kiến trúc)."""
    device = device or get_device()
    out_dir = model_dir(cfg, dataset)
    ckpt = torch.load(out_dir / "malstm_best.pt", map_location=device)
    vocab = Vocab.load(out_dir / "malstm_vocab.json")
    model = MaLSTM(np.zeros((ckpt["vocab_size"], ckpt["emb_dim"]), dtype=np.float32), ckpt["hidden_size"],
                   bidirectional=ckpt.get("bidirectional", False), pooling=ckpt.get("pooling", "last"),
                   dropout=ckpt.get("dropout", 0.0))
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, vocab, ckpt


@torch.no_grad()
def score_pairs(model: MaLSTM, vocab: Vocab, q1s, q2s, tokenize, max_len: int,
                batch_size: int = 256, device: torch.device | None = None) -> np.ndarray:
    """Độ tương đồng MaLSTM cho danh sách cặp câu."""
    device = device or next(model.parameters()).device
    ids1, len1, ids2, len2 = encode_pairs(q1s, q2s, tokenize, vocab, max_len)
    model.eval()
    out = []
    for s in range(0, len(ids1), batch_size):
        e = s + batch_size
        out.append(model(ids1[s:e].to(device), len1[s:e], ids2[s:e].to(device), len2[s:e]).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def score_split(cfg: dict, dataset: str, split: str) -> np.ndarray:
    """Điểm MaLSTM (checkpoint tốt nhất) trên một tập."""
    model, vocab, ckpt = load_malstm(cfg, dataset)
    df = load_split(cfg, dataset, split)
    tokenize = get_tokenizer(dataset_lang(dataset), cfg)
    return score_pairs(model, vocab, df["q1"], df["q2"], tokenize, ckpt["max_len"],
                       batch_size=cfg["malstm"]["batch_size"] * 4)
