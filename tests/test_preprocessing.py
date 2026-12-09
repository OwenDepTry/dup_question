import numpy as np

from src.preprocessing import PAD_IDX, UNK_IDX, Vocab, normalize_text, pad_sequences, strip_accents, tokenize_en


def test_strip_accents_vietnamese():
    assert strip_accents("Mật khẩu đổi thế nào?") == "Mat khau doi the nao?"
    assert strip_accents("Đà Nẵng") == "Da Nang"
    assert strip_accents("không dấu") == "khong dau"
    assert strip_accents("abc 123") == "abc 123"
    assert strip_accents(None) == ""


def test_strip_accents_handles_decomposed_unicode():
    decomposed = "Việt"  # "Việt" viết dạng NFD
    assert strip_accents(decomposed) == "Viet"


def test_normalize_text():
    assert normalize_text("  Xin   CHÀO\tbạn ") == "xin chào bạn"
    assert normalize_text("Việt") == "việt"  # đưa về NFC
    assert normalize_text(float("nan")) == ""


def test_tokenize_en_keeps_contractions():
    toks = tokenize_en("What's the best way to learn Python?")
    assert toks[0] in ("what's", "what")
    assert "python" in toks


def test_vocab_order_and_unknown():
    vocab = Vocab.build([["a", "b", "a"], ["c", "a", "b"]])
    assert vocab.itos[PAD_IDX] == "<pad>" and vocab.itos[UNK_IDX] == "<unk>"
    assert vocab.itos[2:] == ["a", "b", "c"]  # theo tần suất giảm dần
    assert vocab.encode(["a", "zzz"]) == [2, UNK_IDX]


def test_vocab_min_freq(tmp_path):
    vocab = Vocab.build([["a", "b", "a"]], min_freq=2)
    assert vocab.itos[2:] == ["a"]
    vocab.save(tmp_path / "v.json")
    assert Vocab.load(tmp_path / "v.json").itos == vocab.itos


def test_pad_sequences():
    ids, lengths = pad_sequences([[5, 6, 7], [], [1, 2, 3, 4, 5]], max_len=4)
    assert ids.shape == (3, 4)
    np.testing.assert_array_equal(lengths, [3, 0, 4])
    np.testing.assert_array_equal(ids[0], [5, 6, 7, PAD_IDX])
    np.testing.assert_array_equal(ids[2], [1, 2, 3, 4])
