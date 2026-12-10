import numpy as np
import pytest
import torch

from src.malstm import MaLSTM
from src.preprocessing import Vocab
from src.retrieval import FAQRetriever, evaluate_retrieval

QUESTIONS = ["a b", "a b c", "x y", "x y z", "m n"]
INTENTS = ["A", "A", "X", "X", "M"]
VECS = {"a b": [1, 0, 0], "a b c": [0.9, 0.1, 0], "x y": [0, 1, 0], "x y z": [0.1, 0.9, 0], "m n": [0, 0, 1]}


def _toy(similarity="cosine"):
    return FAQRetriever(lambda texts: np.array([VECS[t] for t in texts], dtype=np.float32), similarity)


@pytest.mark.parametrize("similarity", ["cosine", "manhattan"])
def test_search_returns_nearest_same_intent(similarity):
    r = _toy(similarity).index(QUESTIONS, INTENTS)
    res = r.search("a b", k=2, exclude=0)
    assert res[0]["question"] == "a b c" and res[0]["intent"] == "A"
    assert res[0]["score"] >= res[1]["score"]


def test_evaluate_retrieval_perfect_and_singleton():
    r = _toy().index(QUESTIONS, INTENTS)
    m = evaluate_retrieval(r, [0, 1, 2, 3], ks=(1, 3))
    assert m["recall@1"] == 1.0 and m["mrr"] == 1.0 and m["n_queries"] == 4
    m2 = evaluate_retrieval(r, [4], ks=(1,))  # ý định chỉ có 1 câu: không có câu đúng nào
    assert m2["recall@1"] == 0.0 and m2["mrr"] == 0.0


def test_evaluate_retrieval_rank_two():
    vecs = {"q": [1, 0], "wrong": [0.99, 0.1], "right": [0.5, 0.5]}
    r = FAQRetriever(lambda t: np.array([vecs[x] for x in t], dtype=np.float32), "cosine")
    r.index(["q", "wrong", "right"], ["A", "B", "A"])
    m = evaluate_retrieval(r, [0], ks=(1, 2))
    assert m["recall@1"] == 0.0 and m["recall@2"] == 1.0 and m["mrr"] == pytest.approx(0.5)


def test_malstm_retriever_matches_pair_score():
    torch.manual_seed(0)
    emb = np.random.default_rng(0).normal(size=(10, 6)).astype(np.float32)
    model = MaLSTM(emb, hidden_size=5, pooling="max").eval()
    vocab = Vocab.build([["a", "b", "c", "d", "e", "f"]])
    tok = str.split
    r = FAQRetriever.from_malstm(model, vocab, tok, max_len=8).index(["a b", "c d e", "f"], ["1", "2", "3"])
    s = r.scores(["a b c"])[0]
    ids = lambda t: torch.tensor([vocab.encode(t.split())])
    with torch.no_grad():
        pair = model(ids("a b c"), torch.tensor([3]), ids("c d e"), torch.tensor([3]))
    assert s[1] == pytest.approx(pair.item(), rel=1e-5)


def test_index_required():
    with pytest.raises(RuntimeError):
        _toy().scores(["a b"])
