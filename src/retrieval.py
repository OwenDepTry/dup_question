"""Tìm câu FAQ gần nhất: cho một câu hỏi mới, xếp hạng các câu hỏi trong kho FAQ theo độ tương đồng.

Mỗi phương pháp được quy về một bộ mã hóa câu -> vector và một hàm tương đồng:
  tfidf, w2v_*: cosine giữa các vector
  malstm:       exp(-‖h1 − h2‖₁), đúng như khi MaLSTM chấm một cặp
Đánh giá bằng Recall@k (trong k kết quả đầu có câu cùng ý định không) và MRR (nghịch đảo thứ hạng của câu
cùng ý định đầu tiên), trung bình trên các câu truy vấn.
"""
from __future__ import annotations

from typing import Callable, Iterable, Sequence

import numpy as np
import torch

from src.preprocessing import pad_sequences


def _l2_normalize(m: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(m, axis=1, keepdims=True)
    return np.divide(m, norm, out=np.zeros_like(m), where=norm > 0)


class FAQRetriever:
    """Kho câu hỏi FAQ đã mã hóa sẵn, hỗ trợ tìm k câu gần nhất."""

    def __init__(self, encode: Callable[[list[str]], np.ndarray], similarity: str):
        if similarity not in ("cosine", "manhattan"):
            raise ValueError("similarity phải là 'cosine' hoặc 'manhattan'")
        self._encode, self.similarity = encode, similarity
        self.questions: list[str] = []
        self.intents: np.ndarray = np.array([])
        self._bank: np.ndarray | None = None

    # ------------------------------------------------------------ tạo từ các mô hình của dự án
    @classmethod
    def from_tfidf(cls, model) -> "FAQRetriever":
        return cls(lambda texts: model.transform(texts).toarray().astype(np.float32), "cosine")

    @classmethod
    def from_w2v(cls, model) -> "FAQRetriever":
        return cls(lambda texts: model.embed(texts).astype(np.float32), "cosine")

    @classmethod
    def from_malstm(cls, model, vocab, tokenize, max_len: int, batch_size: int = 256) -> "FAQRetriever":
        device = next(model.parameters()).device

        @torch.no_grad()
        def encode(texts: list[str]) -> np.ndarray:
            model.eval()
            ids, lengths = pad_sequences([vocab.encode(tokenize(t)) for t in texts], max_len)
            ids_t, len_t = torch.from_numpy(ids), torch.from_numpy(lengths)
            out = [model.encode(ids_t[s:s + batch_size].to(device), len_t[s:s + batch_size]).cpu()
                   for s in range(0, len(texts), batch_size)]
            return torch.cat(out).numpy() if out else np.zeros((0, 0), dtype=np.float32)

        return cls(encode, "manhattan")

    # ------------------------------------------------------------ dùng
    def index(self, questions: Iterable[str], intents: Iterable[str]) -> "FAQRetriever":
        """Mã hóa toàn bộ kho câu hỏi một lần."""
        self.questions = list(questions)
        self.intents = np.asarray(list(intents))
        if len(self.questions) != len(self.intents):
            raise ValueError("questions và intents phải cùng độ dài")
        self._bank = self._prepare(self._encode(self.questions))
        return self

    def _prepare(self, m: np.ndarray) -> np.ndarray:
        return _l2_normalize(m) if self.similarity == "cosine" else m

    def scores(self, queries: Sequence[str]) -> np.ndarray:
        """Ma trận tương đồng [số truy vấn, số câu trong kho]."""
        if self._bank is None:
            raise RuntimeError("Gọi index() trước.")
        q = self._prepare(self._encode(list(queries)))
        if self.similarity == "cosine":
            return q @ self._bank.T
        dist = torch.cdist(torch.from_numpy(q).float(), torch.from_numpy(self._bank).float(), p=1)
        return torch.exp(-dist).numpy()

    def search(self, query: str, k: int = 3, exclude: int | None = None) -> list[dict]:
        """k câu gần nhất: [{'question', 'intent', 'score', 'index'}], giảm dần theo score."""
        s = self.scores([query])[0]
        if exclude is not None:
            s[exclude] = -np.inf
        top = np.argsort(-s, kind="stable")[:k]
        return [{"question": self.questions[i], "intent": str(self.intents[i]), "score": float(s[i]), "index": int(i)}
                for i in top]


def evaluate_retrieval(retriever: FAQRetriever, query_idx: Sequence[int], ks: Sequence[int] = (1, 3, 5)) -> dict:
    """Recall@k và MRR khi lần lượt dùng các câu trong kho (chỉ số query_idx) làm truy vấn.

    Câu truy vấn được loại khỏi kết quả của chính nó. Câu "đúng" là câu cùng ý định.
    """
    query_idx = np.asarray(query_idx)
    s = retriever.scores([retriever.questions[i] for i in query_idx])
    s[np.arange(len(query_idx)), query_idx] = -np.inf
    order = np.argsort(-s, axis=1, kind="stable")
    relevant = retriever.intents[order] == retriever.intents[query_idx][:, None]
    relevant &= order != query_idx[:, None]  # chính câu truy vấn không tính là câu đúng
    first_hit = np.where(relevant.any(axis=1), relevant.argmax(axis=1) + 1, np.inf)
    out = {f"recall@{k}": float(np.mean(first_hit <= k)) for k in ks}
    out["mrr"] = float(np.mean(1.0 / first_hit))
    out["n_queries"] = int(len(query_idx))
    return out
