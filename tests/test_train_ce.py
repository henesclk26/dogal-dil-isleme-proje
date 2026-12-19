"""src/train_ce.py ve src/dense.py yardımcı fonksiyonları için birim testleri."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.train_ce import split_train_val, build_examples, sentence_text  # noqa: E402
from src.dense import compute_rrf  # noqa: E402


def make_pairs():
    pairs = []
    for c in range(40):
        for page in ["A", "B"] if c % 3 == 0 else ["A"]:
            pairs.append({
                "pair_id": f"{c}_{page}", "claim_id": c, "claim": f"iddia {c}", "label": "SUPPORTS",
                "page": page + "_-LRB-x-RRB-",
                "sentences": [{"id": i, "text": f"tümce {i}"} for i in range(6)],
                "gold_ids": [c % 6],
            })
    return pairs


def test_split_is_claim_level_and_disjoint():
    tr, va = split_train_val(make_pairs(), val_frac=0.25, n_claims=0, seed=1)
    tr_ids, va_ids = {p["claim_id"] for p in tr}, {p["claim_id"] for p in va}
    assert tr_ids.isdisjoint(va_ids)
    assert len(va_ids) == 10 and len(tr_ids) == 30


def test_split_subset_size():
    tr, _ = split_train_val(make_pairs(), val_frac=0.25, n_claims=5, seed=1)
    assert len({p["claim_id"] for p in tr}) == 5


def test_build_examples_negatives_same_page_and_ratio():
    pairs = make_pairs()[:3]
    ex = build_examples(pairs, neg_per_pos=2, prefix_title=False, seed=0)
    assert sum(1 for e in ex if e[2] == 1.0) == 3
    assert sum(1 for e in ex if e[2] == 0.0) == 6
    for claim, text, lab in ex:
        pair = next(p for p in pairs if p["claim"] == claim)
        gold_text = f"tümce {pair['gold_ids'][0]}"
        assert (text == gold_text) == (lab == 1.0)


def test_sentence_text_prefix_normalized():
    p = make_pairs()[0]
    assert sentence_text(p, p["sentences"][0], True) == "A (x) : tümce 0"
    assert sentence_text(p, p["sentences"][0], False) == "tümce 0"


def test_rrf_tie_break_and_union():
    fused = compute_rrf({"p": [1, 2, 3]}, {"p": [2, 1, 3]}, k=60)
    assert fused["p"] == [1, 2, 3]  # 1 ve 2 eşit skor → küçük kimlik önde
