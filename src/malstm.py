"""Siamese LSTM (MaLSTM): hai nhánh dùng chung Embedding + LSTM, similarity = exp(-||h1 - h2||_1)."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from src.preprocessing import PAD_IDX, UNK_IDX, Vocab, strip_accents

POOLINGS = ("last", "max", "mean")


_ACCENT_MAP_CACHE: dict[int, dict[str, str]] = {}


def _kv_accent_map(kv) -> dict[str, str]:
    """Dạng bỏ dấu -> từ có dấu đứng trước nhất trong Word2Vec (file word2vec thường xếp theo tần suất giảm dần)."""
    key = id(kv)
    if key not in _ACCENT_MAP_CACHE:
        amap: dict[str, str] = {}
        for word in kv.index_to_key:
            amap.setdefault(strip_accents(word), word)
        _ACCENT_MAP_CACHE[key] = amap
    return _ACCENT_MAP_CACHE[key]


def build_embedding_matrix(vocab: Vocab, kv, oov_std: float, seed: int,
                           accent_fallback: bool = False) -> tuple[np.ndarray, float]:
    """Ma trận embedding [len(vocab), dim] khởi tạo từ Word2Vec.

    <pad> và <unk> = vector 0; từ không có trong Word2Vec = ngẫu nhiên N(0, oov_std) với seed cố định.
    accent_fallback=True: từ không dấu không có trong Word2Vec mượn vector của dạng có dấu tương ứng, ưu tiên dạng
    có dấu xuất hiện nhiều nhất trong chính vocabulary (tức tập train), sau đó đến dạng đứng trước nhất trong Word2Vec.
    Trả về (ma trận, tỉ lệ từ có vector từ Word2Vec, kể cả vector mượn).
    """
    rng = np.random.default_rng(seed)
    dim = kv.vector_size
    matrix = rng.normal(0.0, oov_std, size=(len(vocab), dim)).astype(np.float32)
    matrix[PAD_IDX] = 0.0
    matrix[UNK_IDX] = 0.0
    in_vocab_map: dict[str, str] = {}
    if accent_fallback:  # vocab.itos xếp theo tần suất giảm dần -> giữ dạng có dấu gặp đầu tiên
        for word in vocab.itos[2:]:
            if word in kv.key_to_index and strip_accents(word) != word:
                in_vocab_map.setdefault(strip_accents(word), word)
    hits = 0
    for idx, word in enumerate(vocab.itos):
        if idx in (PAD_IDX, UNK_IDX):
            continue
        if word in kv.key_to_index:
            matrix[idx] = kv[word]
            hits += 1
        elif accent_fallback and strip_accents(word) == word:
            target = in_vocab_map.get(word) or _kv_accent_map(kv).get(word)
            if target is not None:
                matrix[idx] = kv[target]
                hits += 1
    coverage = hits / max(1, len(vocab) - 2)
    return matrix, coverage


class MaLSTM(nn.Module):
    """Mỗi câu -> Embedding -> LSTM -> vector câu h. Hai câu dùng CHUNG bộ trọng số.

    Mặc định (bidirectional=False, pooling='last', dropout=0) đúng như MaLSTM gốc: h = hidden state cuối.
    pooling='max'/'mean' lấy max/trung bình trên mọi bước thời gian (bỏ qua padding).
    """

    def __init__(self, embedding_matrix: np.ndarray, hidden_size: int = 50, freeze_embedding: bool = False,
                 bidirectional: bool = False, pooling: str = "last", dropout: float = 0.0):
        super().__init__()
        if pooling not in POOLINGS:
            raise ValueError(f"pooling phải là một trong {POOLINGS}")
        weights = torch.as_tensor(embedding_matrix, dtype=torch.float32)
        self.embedding = nn.Embedding.from_pretrained(weights, freeze=freeze_embedding, padding_idx=PAD_IDX)
        self.lstm = nn.LSTM(input_size=weights.shape[1], hidden_size=hidden_size, batch_first=True,
                            bidirectional=bidirectional)
        self.dropout = nn.Dropout(dropout)
        self.pooling = pooling

    def encode(self, ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """ids [B, T], lengths [B] -> h [B, hidden * số chiều LSTM]. Dùng packing để bỏ qua phần padding."""
        emb = self.dropout(self.embedding(ids))
        lengths = lengths.clamp(min=1).cpu()  # câu rỗng: coi như 1 token <pad> (vector 0)
        packed = pack_padded_sequence(emb, lengths, batch_first=True, enforce_sorted=False)
        out, (h_n, _) = self.lstm(packed)
        if self.pooling == "last":
            return torch.cat([h_n[-2], h_n[-1]], dim=1) if self.lstm.bidirectional else h_n[-1]
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=ids.size(1))
        mask = (torch.arange(ids.size(1), device=out.device)[None, :] < lengths.to(out.device)[:, None]).unsqueeze(-1)
        if self.pooling == "max":
            return out.masked_fill(~mask, float("-inf")).max(dim=1).values
        return (out * mask).sum(dim=1) / mask.sum(dim=1)

    def forward(self, ids1, len1, ids2, len2) -> torch.Tensor:
        """Độ tương đồng Manhattan, trong khoảng (0, 1]."""
        h1 = self.encode(ids1, len1)
        h2 = self.encode(ids2, len2)
        return torch.exp(-torch.sum(torch.abs(h1 - h2), dim=1))
