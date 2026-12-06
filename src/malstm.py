"""Siamese LSTM (MaLSTM): hai nhánh dùng chung Embedding + LSTM, similarity = exp(-||h1 - h2||_1)."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

from src.preprocessing import PAD_IDX, UNK_IDX, Vocab


def build_embedding_matrix(vocab: Vocab, kv, oov_std: float, seed: int) -> tuple[np.ndarray, float]:
    """Ma trận embedding [len(vocab), dim] khởi tạo từ Word2Vec.

    <pad> và <unk> = vector 0; từ không có trong Word2Vec = ngẫu nhiên N(0, oov_std) với seed cố định.
    Trả về (ma trận, tỉ lệ từ có trong Word2Vec).
    """
    rng = np.random.default_rng(seed)
    dim = kv.vector_size
    matrix = rng.normal(0.0, oov_std, size=(len(vocab), dim)).astype(np.float32)
    matrix[PAD_IDX] = 0.0
    matrix[UNK_IDX] = 0.0
    hits = 0
    for idx, word in enumerate(vocab.itos):
        if idx in (PAD_IDX, UNK_IDX):
            continue
        if word in kv.key_to_index:
            matrix[idx] = kv[word]
            hits += 1
    coverage = hits / max(1, len(vocab) - 2)
    return matrix, coverage


class MaLSTM(nn.Module):
    """Mỗi câu -> Embedding -> LSTM -> hidden state cuối h. Hai câu dùng CHUNG bộ trọng số."""

    def __init__(self, embedding_matrix: np.ndarray, hidden_size: int = 50, freeze_embedding: bool = False):
        super().__init__()
        weights = torch.as_tensor(embedding_matrix, dtype=torch.float32)
        self.embedding = nn.Embedding.from_pretrained(weights, freeze=freeze_embedding, padding_idx=PAD_IDX)
        self.lstm = nn.LSTM(input_size=weights.shape[1], hidden_size=hidden_size, batch_first=True)

    def encode(self, ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """ids [B, T], lengths [B] -> h [B, hidden]. Dùng packing để bỏ qua phần padding."""
        emb = self.embedding(ids)
        lengths = lengths.clamp(min=1).cpu()  # câu rỗng: coi như 1 token <pad> (vector 0)
        packed = pack_padded_sequence(emb, lengths, batch_first=True, enforce_sorted=False)
        _, (h_n, _) = self.lstm(packed)
        return h_n[-1]

    def forward(self, ids1, len1, ids2, len2) -> torch.Tensor:
        """Độ tương đồng Manhattan, trong khoảng (0, 1]."""
        h1 = self.encode(ids1, len1)
        h2 = self.encode(ids2, len2)
        return torch.exp(-torch.sum(torch.abs(h1 - h2), dim=1))
