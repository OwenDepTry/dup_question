import numpy as np
import pytest
import torch
from gensim.models import KeyedVectors

from src.evaluate import compute_metrics, find_best_threshold, threshold_for_precision
from src.malstm import MaLSTM, build_embedding_matrix
from src.preprocessing import Vocab


def _model(**kw):
    torch.manual_seed(0)
    emb = np.random.default_rng(0).normal(size=(20, 8)).astype(np.float32)
    emb[0] = 0
    return MaLSTM(emb, hidden_size=6, **kw).eval()


def _batch():
    ids1 = torch.tensor([[2, 3, 4, 0], [5, 6, 0, 0], [7, 8, 9, 10]])
    ids2 = torch.tensor([[4, 3, 0, 0], [5, 6, 0, 0], [11, 12, 0, 0]])
    return ids1, torch.tensor([3, 2, 4]), ids2, torch.tensor([2, 2, 2])


@pytest.mark.parametrize("pooling", ["last", "max", "mean"])
@pytest.mark.parametrize("bidirectional", [False, True])
def test_similarity_range_and_symmetry(pooling, bidirectional):
    model = _model(pooling=pooling, bidirectional=bidirectional)
    ids1, len1, ids2, len2 = _batch()
    with torch.no_grad():
        s12 = model(ids1, len1, ids2, len2)
        s21 = model(ids2, len2, ids1, len1)
    assert s12.shape == (3,)
    assert torch.all(s12 > 0) and torch.all(s12 <= 1)
    torch.testing.assert_close(s12, s21)  # hai nhánh dùng chung trọng số -> đối xứng
    assert s12[1].item() == pytest.approx(1.0)  # hai câu giống hệt -> khoảng cách 0


def test_padding_does_not_change_encoding():
    model = _model(pooling="max")
    with torch.no_grad():
        a = model.encode(torch.tensor([[2, 3, 4]]), torch.tensor([3]))
        b = model.encode(torch.tensor([[2, 3, 4, 0, 0, 0]]), torch.tensor([3]))
    torch.testing.assert_close(a, b)


def test_invalid_pooling():
    with pytest.raises(ValueError):
        _model(pooling="attention")


def _kv(words):
    kv = KeyedVectors(vector_size=4)
    kv.add_vectors(words, np.eye(len(words), 4, dtype=np.float32) + np.arange(len(words))[:, None])
    return kv


def test_embedding_matrix_default_and_accent_fallback():
    kv = _kv(["không", "được", "mật_khẩu"])
    vocab = Vocab.build([["không", "khong", "mật_khẩu", "mat_khau", "duoc", "xyz"]])
    m0, cov0 = build_embedding_matrix(vocab, kv, 0.1, seed=1)
    m1, cov1 = build_embedding_matrix(vocab, kv, 0.1, seed=1, accent_fallback=True)
    i = vocab.stoi
    assert np.all(m0[0] == 0) and np.all(m0[1] == 0)
    np.testing.assert_array_equal(m0[i["không"]], kv["không"])
    assert not np.allclose(m0[i["khong"]], kv["không"])  # tắt fallback: từ không dấu là ngẫu nhiên
    np.testing.assert_array_equal(m1[i["khong"]], kv["không"])  # ưu tiên dạng có dấu có trong vocab
    np.testing.assert_array_equal(m1[i["mat_khau"]], kv["mật_khẩu"])
    np.testing.assert_array_equal(m1[i["duoc"]], kv["được"])  # dạng có dấu chỉ có trong Word2Vec
    np.testing.assert_array_equal(m0[i["xyz"]], m1[i["xyz"]])  # từ lạ vẫn ngẫu nhiên như cũ
    assert cov1 > cov0


def test_threshold_and_metrics():
    y = np.array([0, 0, 1, 1, 1])
    s = np.array([0.1, 0.4, 0.35, 0.8, 0.9])
    thr, f1 = find_best_threshold(y, s)
    m = compute_metrics(y, s, thr)
    assert m["f1"] == pytest.approx(f1)
    assert 0.5 < m["roc_auc"] <= 1.0


def test_threshold_for_precision():
    y = np.array([0, 1, 0, 1, 1, 0, 1])
    s = np.array([0.1, 0.2, 0.3, 0.6, 0.7, 0.75, 0.9])
    thr, p, r = threshold_for_precision(y, s, 0.75)
    pred = s >= thr
    assert p >= 0.75 and (y[pred] == 1).mean() == pytest.approx(p)
    assert r == pytest.approx(pred[y == 1].mean())
    f1_thr, _ = find_best_threshold(y, s)
    assert thr >= f1_thr  # đòi precision cao hơn -> ngưỡng không thấp hơn
