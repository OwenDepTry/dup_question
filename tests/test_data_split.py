from pathlib import Path

import pandas as pd
import pytest

from src.data_vi_faq import split_intents, split_intents_cv

FAQ = Path(__file__).resolve().parents[1] / "data" / "raw" / "faq_vi.csv"


@pytest.fixture(scope="module")
def faq():
    return pd.read_csv(FAQ)


def _disjoint(g):
    return not (g["train"] & g["val"]) and not (g["train"] & g["test"]) and not (g["val"] & g["test"])


def test_split_intents_no_leakage(faq):
    g = split_intents(faq, 0.1, 0.1, seed=42)
    assert _disjoint(g)
    assert len(g["train"]) + len(g["val"]) + len(g["test"]) == faq["intent"].nunique()
    assert (len(g["val"]), len(g["test"])) == (12, 12)


def test_split_intents_is_deterministic(faq):
    assert split_intents(faq, 0.1, 0.1, seed=7) == split_intents(faq, 0.1, 0.1, seed=7)
    assert split_intents(faq, 0.1, 0.1, seed=7) != split_intents(faq, 0.1, 0.1, seed=8)


def test_cv_folds_partition_all_intents(faq):
    tests = []
    for k in range(5):
        g = split_intents_cv(faq, 5, k, 0.1, seed=42)
        assert _disjoint(g)
        assert len(g["train"]) + len(g["val"]) + len(g["test"]) == faq["intent"].nunique()
        tests.append(g["test"])
    union = set().union(*tests)
    assert sum(map(len, tests)) == len(union) == faq["intent"].nunique()


def test_cv_rejects_bad_fold(faq):
    with pytest.raises(ValueError):
        split_intents_cv(faq, 5, 5, 0.1, seed=42)
