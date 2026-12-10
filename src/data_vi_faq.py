"""FAQ tiếng Việt: chia nhóm ý định train/val/test, sinh cặp dương, âm ngẫu nhiên và hard negative.

Gọi từ notebooks/01_prepare_data.ipynb: prepare_vi_faq(cfg).
Đầu ra (data/processed/):
  - vi_faq_{train,val,test}.csv: q1, q2, label, pair_type, intent1, intent2
  - vi_faq_questions_{train,val,test}.csv: question, intent (corpus từng tập, dùng để huấn luyện Word2Vec trên train)
"""
from __future__ import annotations

import itertools
import unicodedata
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from src.preprocessing import (SPLITS, get_path, get_tokenizer, normalize_text, set_seed,
                               split_paths)


def clean_question(text: str) -> str:
    """Chuẩn hóa NFC và gộp khoảng trắng nhưng giữ chữ hoa (để hiển thị câu gốc dễ đọc)."""
    return " ".join(unicodedata.normalize("NFC", text).split())


def load_faq(path: Path, question_col: str, intent_col: str) -> pd.DataFrame:
    """Đọc FAQ (.csv/.xlsx), chuẩn hóa NFC, bỏ dòng thiếu và câu hỏi trùng. Trả về cột question, intent."""
    if not path.exists():
        raise FileNotFoundError(f"Không thấy file FAQ: {path} (sửa paths.vi_faq_file trong config.yaml)")
    if path.suffix.lower() in {".xlsx", ".xls"}:
        df = pd.read_excel(path)
    else:
        df = pd.read_csv(path)
    missing = [c for c in (question_col, intent_col) if c not in df.columns]
    if missing:
        raise ValueError(f"Thiếu cột {missing} trong {path}; các cột hiện có: {list(df.columns)}")

    df = df[[question_col, intent_col]].dropna()
    df.columns = ["question", "intent"]
    df["question"] = df["question"].astype(str).map(clean_question)
    df["intent"] = df["intent"].astype(str).str.strip()
    df = df[(df["question"] != "") & (df["intent"] != "")]

    # Câu hỏi giống hệt nhau (sau chuẩn hóa) chỉ giữ một lần; nếu khác ý định thì cảnh báo
    key = df["question"].map(normalize_text)
    conflict = df.assign(_k=key).groupby("_k")["intent"].nunique()
    n_conflict = int((conflict > 1).sum())
    if n_conflict:
        warnings.warn(f"{n_conflict} câu hỏi xuất hiện ở nhiều ý định; giữ lần xuất hiện đầu tiên.")
    df = df.loc[~key.duplicated()].reset_index(drop=True)
    return df


def split_intents(df: pd.DataFrame, val_ratio: float, test_ratio: float,
                  seed: int) -> dict[str, set[str]]:
    """Chia NHÓM Ý ĐỊNH (không phải câu) để không ý định nào xuất hiện ở 2 tập.

    Ý định có >= 2 câu (sinh được cặp dương) và ý định 1 câu được chia riêng theo cùng tỉ lệ,
    để tập val/test luôn có cặp dương.
    """
    rng = np.random.default_rng(seed)
    sizes = df.groupby("intent").size()
    multi = np.array(sorted(sizes[sizes >= 2].index))
    single = np.array(sorted(sizes[sizes < 2].index))
    if len(multi) < 3:
        raise ValueError(f"Cần ít nhất 3 ý định có >= 2 câu hỏi để chia train/val/test (hiện có {len(multi)}).")

    def _split(arr: np.ndarray, min_one: bool) -> tuple[list, list, list]:
        arr = arr.copy()
        rng.shuffle(arr)
        n = len(arr)
        n_test = int(round(n * test_ratio))
        n_val = int(round(n * val_ratio))
        if min_one:
            n_test, n_val = max(1, n_test), max(1, n_val)
        if n_test + n_val >= n and n > 0:
            raise ValueError("val_ratio + test_ratio quá lớn so với số ý định.")
        return list(arr[n_test + n_val:]), list(arr[n_test:n_test + n_val]), list(arr[:n_test])

    tr_m, va_m, te_m = _split(multi, min_one=True)
    tr_s, va_s, te_s = _split(single, min_one=False)
    return {"train": set(tr_m + tr_s), "val": set(va_m + va_s), "test": set(te_m + te_s)}


def split_intents_cv(df: pd.DataFrame, n_folds: int, fold: int, val_ratio: float,
                     seed: int) -> dict[str, set[str]]:
    """Kiểm định chéo theo ý định: chia ý định thành n_folds phần, fold `fold` làm test.

    Trong các ý định còn lại, round(tổng số ý định × val_ratio) ý định làm val, phần còn lại làm train.
    Ý định có >= 2 câu và ý định 1 câu được chia riêng (như split_intents). Với cùng seed, các fold rời nhau
    và hợp lại thành toàn bộ ý định.
    """
    if not 0 <= fold < n_folds:
        raise ValueError(f"fold phải trong [0, {n_folds - 1}]")
    rng = np.random.default_rng(seed)
    sizes = df.groupby("intent").size()
    groups = {"train": set(), "val": set(), "test": set()}
    for arr in (np.array(sorted(sizes[sizes >= 2].index)), np.array(sorted(sizes[sizes < 2].index))):
        if len(arr) == 0:
            continue
        arr = arr.copy()
        rng.shuffle(arr)
        folds = np.array_split(arr, n_folds)
        test = list(folds[fold])
        rest = np.concatenate([folds[k] for k in range(n_folds) if k != fold])
        rest = rest.copy()
        np.random.default_rng(seed + 1 + fold).shuffle(rest)
        n_val = int(round(len(arr) * val_ratio))
        groups["test"] |= set(test)
        groups["val"] |= set(rest[:n_val])
        groups["train"] |= set(rest[n_val:])
    if not groups["train"] or not groups["val"] or not groups["test"]:
        raise ValueError("Quá ít ý định để chia theo fold.")
    return groups


def _positive_pairs(intents: np.ndarray, max_per_intent: int | None,
                    rng: np.random.Generator) -> list[tuple[int, int]]:
    """Mọi cặp câu cùng ý định; lấy mẫu ngẫu nhiên nếu vượt max_per_intent."""
    pairs: list[tuple[int, int]] = []
    for intent in sorted(set(intents)):
        idx = np.flatnonzero(intents == intent)
        combos = list(itertools.combinations(idx.tolist(), 2))
        if max_per_intent is not None and len(combos) > max_per_intent:
            keep = np.sort(rng.choice(len(combos), size=max_per_intent, replace=False))
            combos = [combos[k] for k in keep]
        pairs.extend(combos)
    return pairs


def _hard_negative_pairs(X, intents: np.ndarray, top_k: int, n_needed: int,
                         exclude: set[tuple[int, int]], chunk: int = 2000) -> list[tuple[int, int]]:
    """Với mỗi câu, lấy top_k câu KHÁC ý định có cosine TF-IDF cao nhất; chọn n_needed cặp có cosine lớn nhất."""
    n = X.shape[0]
    if n_needed <= 0 or n < 2:
        return []
    candidates: dict[tuple[int, int], float] = {}
    k = min(top_k, n - 1)
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        sims = (X[start:end] @ X.T).toarray()  # X đã chuẩn hóa L2 -> tích vô hướng = cosine
        for r, i in enumerate(range(start, end)):
            row = sims[r]
            row[intents == intents[i]] = -1.0  # loại câu cùng ý định (gồm chính nó)
            top = np.argpartition(-row, k - 1)[:k]
            for j in top:
                if row[j] > 0:
                    key = (min(i, int(j)), max(i, int(j)))
                    candidates[key] = float(row[j])
    ranked = sorted(candidates.items(), key=lambda kv: (-kv[1], kv[0]))
    return [pair for pair, _ in ranked if pair not in exclude][:n_needed]


def _random_negative_pairs(intents: np.ndarray, n_needed: int, exclude: set[tuple[int, int]],
                           rng: np.random.Generator) -> list[tuple[int, int]]:
    """Lấy ngẫu nhiên cặp câu khác ý định, không trùng với các cặp đã có."""
    n = len(intents)
    pairs: list[tuple[int, int]] = []
    seen = set(exclude)
    attempts, max_attempts = 0, max(1000, n_needed * 50)
    while len(pairs) < n_needed and attempts < max_attempts:
        attempts += 1
        i, j = (int(v) for v in rng.integers(0, n, size=2))
        if i == j or intents[i] == intents[j]:
            continue
        key = (min(i, j), max(i, j))
        if key in seen:
            continue
        seen.add(key)
        pairs.append(key)
    return pairs


def build_pairs(split_df: pd.DataFrame, X, vcfg: dict, rng: np.random.Generator,
                split_name: str) -> pd.DataFrame:
    """Sinh cặp dương + âm (ngẫu nhiên và hard) cho một tập."""
    questions = split_df["question"].tolist()
    intents = split_df["intent"].to_numpy()

    pos = _positive_pairs(intents, vcfg.get("max_pos_per_intent"), rng)
    n_neg = int(round(len(pos) * vcfg["neg_per_pos"]))
    n_hard = int(round(n_neg * vcfg["hard_neg_ratio"]))

    used = set(pos)
    hard = _hard_negative_pairs(X, intents, vcfg["hard_neg_top_k"], n_hard, used)
    if len(hard) < n_hard:
        warnings.warn(f"[{split_name}] chỉ tìm được {len(hard)}/{n_hard} hard negative; bù bằng âm ngẫu nhiên.")
    used.update(hard)
    rand = _random_negative_pairs(intents, n_neg - len(hard), used, rng)
    if len(hard) + len(rand) < n_neg:
        warnings.warn(f"[{split_name}] chỉ tạo được {len(hard) + len(rand)}/{n_neg} cặp âm (quá ít ý định/câu).")

    rows = ([(i, j, 1, "pos") for i, j in pos]
            + [(i, j, 0, "hard_neg") for i, j in hard]
            + [(i, j, 0, "rand_neg") for i, j in rand])
    out = pd.DataFrame({
        "q1": [questions[i] for i, _, _, _ in rows],
        "q2": [questions[j] for _, j, _, _ in rows],
        "label": [lab for _, _, lab, _ in rows],
        "pair_type": [t for _, _, _, t in rows],
        "intent1": [intents[i] for i, _, _, _ in rows],
        "intent2": [intents[j] for _, j, _, _ in rows],
    })
    return out.sample(frac=1.0, random_state=int(rng.integers(0, 2**31 - 1))).reset_index(drop=True)


def prepare_vi_faq(cfg: dict, cv_fold: int | None = None) -> dict[str, pd.DataFrame]:
    """Toàn bộ pipeline FAQ; ghi CSV ra data/processed và trả về dict các tập cặp.

    cv_fold=None: chia ngẫu nhiên theo val_ratio/test_ratio như mặc định.
    cv_fold=k: kiểm định chéo theo ý định (vi_faq.cv_folds phần), fold k làm test.
    """
    seed = cfg["seed"]
    vcfg = cfg["vi_faq"]
    set_seed(seed)
    rng = np.random.default_rng(seed)

    df = load_faq(get_path(cfg, "vi_faq_file"), vcfg["question_col"], vcfg["intent_col"])
    if cv_fold is None:
        groups = split_intents(df, vcfg["val_ratio"], vcfg["test_ratio"], seed)
    else:
        groups = split_intents_cv(df, vcfg.get("cv_folds", 5), cv_fold, vcfg["val_ratio"], seed)
    parts = {s: df[df["intent"].isin(groups[s])].reset_index(drop=True) for s in SPLITS}

    # TF-IDF để tìm hard negative: CHỈ fit trên câu hỏi của tập train
    tokenize = get_tokenizer("vi", cfg)
    tok_text = {s: [" ".join(tokenize(q)) for q in parts[s]["question"]] for s in SPLITS}
    vectorizer = TfidfVectorizer(tokenizer=str.split, lowercase=False, token_pattern=None,
                                 ngram_range=tuple(cfg["tfidf"]["ngram_range"]), sublinear_tf=True)
    vectorizer.fit(tok_text["train"])

    pair_paths = split_paths(cfg, "vi_faq")
    out_dir = pair_paths["train"].parent
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[vi_faq] {len(df)} câu hỏi, {df['intent'].nunique()} ý định")

    results: dict[str, pd.DataFrame] = {}
    for s in SPLITS:
        X = vectorizer.transform(tok_text[s])
        pairs = build_pairs(parts[s], X, vcfg, rng, s)
        pairs.to_csv(pair_paths[s], index=False)
        parts[s].to_csv(out_dir / f"vi_faq_questions_{s}.csv", index=False)
        counts = pairs["pair_type"].value_counts().to_dict()
        print(f"[vi_faq] {s:5s}: {len(groups[s]):4d} ý định, {len(parts[s]):5d} câu, {len(pairs):6d} cặp "
              f"(pos={counts.get('pos', 0)}, hard={counts.get('hard_neg', 0)}, "
              f"rand={counts.get('rand_neg', 0)}) -> {pair_paths[s]}")
        results[s] = pairs

    # Kiểm tra không rò rỉ ý định giữa các tập
    assert not (groups["train"] & groups["val"]) and not (groups["train"] & groups["test"]) \
        and not (groups["val"] & groups["test"])
    return results


def subsample_train_intents(src_cfg: dict, dst_cfg: dict, n_intents: int, seed: int) -> pd.DataFrame:
    """Đường cong học: giữ nguyên val/test của src_cfg, train chỉ lấy n_intents ý định đầu tiên sau khi xáo.

    Thứ tự xáo cố định theo seed nên các tập con lồng nhau (24 ý định nằm trong 48, 48 nằm trong 72...).
    Cặp train được sinh lại trên tập con (hard negative tìm bằng TF-IDF fit trên chính tập con), ghi vào
    processed_dir của dst_cfg; val/test được chép nguyên từ src_cfg.
    """
    src_paths, dst_paths = split_paths(src_cfg, "vi_faq"), split_paths(dst_cfg, "vi_faq")
    src_dir, dst_dir = src_paths["train"].parent, dst_paths["train"].parent
    questions = pd.read_csv(src_dir / "vi_faq_questions_train.csv")
    intents = np.array(sorted(questions["intent"].unique()))
    if not 2 <= n_intents <= len(intents):
        raise ValueError(f"n_intents phải trong [2, {len(intents)}]")
    np.random.default_rng(seed).shuffle(intents)
    keep = set(intents[:n_intents])
    part = questions[questions["intent"].isin(keep)].reset_index(drop=True)

    tokenize = get_tokenizer("vi", src_cfg)
    texts = [" ".join(tokenize(q)) for q in part["question"]]
    vectorizer = TfidfVectorizer(tokenizer=str.split, lowercase=False, token_pattern=None,
                                 ngram_range=tuple(src_cfg["tfidf"]["ngram_range"]), sublinear_tf=True)
    X = vectorizer.fit_transform(texts)
    pairs = build_pairs(part, X, src_cfg["vi_faq"], np.random.default_rng(seed), "train")

    dst_dir.mkdir(parents=True, exist_ok=True)
    pairs.to_csv(dst_paths["train"], index=False)
    part.to_csv(dst_dir / "vi_faq_questions_train.csv", index=False)
    for s in ("val", "test"):
        pd.read_csv(src_paths[s]).to_csv(dst_paths[s], index=False)
        pd.read_csv(src_dir / f"vi_faq_questions_{s}.csv").to_csv(dst_dir / f"vi_faq_questions_{s}.csv", index=False)
    return pairs

