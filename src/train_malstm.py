"""Huấn luyện MaLSTM: vocab từ train, embedding từ Word2Vec, hoán đổi (q1, q2), BCE, Adam + clipping,
early stopping theo val loss, lưu checkpoint tốt nhất vào models/{dataset}/malstm_best.pt.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from src.evaluate import load_split
from src.malstm import MaLSTM, build_embedding_matrix
from src.preprocessing import (Vocab, dataset_lang, get_path, get_tokenizer, pad_sequences,
                               set_seed)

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


def _run_epoch(model, loader, device, optimizer=None, grad_clip: float | None = None) -> tuple[float, float]:
    """Một epoch train (khi có optimizer) hoặc đánh giá. Trả về (loss trung bình, accuracy @0.5)."""
    training = optimizer is not None
    model.train(training)
    total_loss, correct, count = 0.0, 0, 0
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
            total_loss += loss.item() * len(y)
            correct += ((sim >= 0.5).float() == y).sum().item()
            count += len(y)
    return total_loss / count, correct / count


def train_malstm(cfg: dict, dataset: str, kv) -> dict:
    """Huấn luyện MaLSTM trên một bộ dữ liệu; trả về lịch sử loss/accuracy theo epoch."""
    mcfg, seed = cfg["malstm"], cfg["seed"]
    set_seed(seed)
    device = get_device()
    tokenize = get_tokenizer(dataset_lang(dataset), cfg)
    train_df, val_df = load_split(cfg, dataset, "train"), load_split(cfg, dataset, "val")

    # Vocabulary chỉ từ tập train
    train_tokens = [tokenize(q) for q in list(train_df["q1"]) + list(train_df["q2"])]
    vocab = Vocab.build(train_tokens, cfg["preprocessing"]["min_freq"], cfg["preprocessing"]["max_vocab_size"])
    out_dir = model_dir(cfg, dataset)
    out_dir.mkdir(parents=True, exist_ok=True)
    vocab.save(out_dir / "malstm_vocab.json")

    emb, coverage = build_embedding_matrix(vocab, kv, mcfg["oov_init_std"], seed)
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

    model = MaLSTM(emb, mcfg["hidden_size"], mcfg["freeze_embedding"]).to(device)
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=mcfg["lr"])

    ckpt_path = out_dir / "malstm_best.pt"
    best_loss, bad_epochs = float("inf"), 0
    history: list[dict] = []
    for epoch in range(1, mcfg["epochs"] + 1):
        start = time.time()
        tr_loss, tr_acc = _run_epoch(model, train_loader, device, optimizer, mcfg["grad_clip"])
        va_loss, va_acc = _run_epoch(model, val_loader, device)
        history.append({"epoch": epoch, "train_loss": tr_loss, "train_acc": tr_acc,
                        "val_loss": va_loss, "val_acc": va_acc})
        improved = va_loss < best_loss
        print(f"[{dataset}] epoch {epoch:2d} | train {tr_loss:.4f}/{tr_acc:.3f} | "
              f"val {va_loss:.4f}/{va_acc:.3f} | {time.time() - start:.0f}s" + ("  *" if improved else ""))
        if improved:
            best_loss, bad_epochs = va_loss, 0
            torch.save({"state_dict": model.state_dict(), "vocab_size": len(vocab), "emb_dim": emb.shape[1],
                        "hidden_size": mcfg["hidden_size"], "max_len": max_len,
                        "lang": dataset_lang(dataset), "epoch": epoch, "val_loss": va_loss}, ckpt_path)
        else:
            bad_epochs += 1
            if bad_epochs >= mcfg["patience"]:
                print(f"[{dataset}] early stopping tại epoch {epoch} (tốt nhất: val loss {best_loss:.4f})")
                break

    (out_dir / "malstm_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    return {"history": history, "best_val_loss": best_loss, "checkpoint": str(ckpt_path)}


def load_malstm(cfg: dict, dataset: str, device: torch.device | None = None) -> tuple[MaLSTM, Vocab, dict]:
    """Nạp checkpoint tốt nhất và vocabulary."""
    device = device or get_device()
    out_dir = model_dir(cfg, dataset)
    ckpt = torch.load(out_dir / "malstm_best.pt", map_location=device)
    vocab = Vocab.load(out_dir / "malstm_vocab.json")
    model = MaLSTM(np.zeros((ckpt["vocab_size"], ckpt["emb_dim"]), dtype=np.float32), ckpt["hidden_size"])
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
