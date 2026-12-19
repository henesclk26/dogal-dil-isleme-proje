"""
Birim Testleri: Veri Hazırlama (src/prepare.py)

Bu modül; metin normalizasyonu, başlık normalizasyonu, satır ayrıştırma,
tümce kimliği koruma ve çift çıkarma fonksiyonlarının doğruluğunu test eder.
"""

import unittest
import unicodedata
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.prepare import (
    normalize_text,
    normalize_title,
    parse_wiki_lines,
    extract_claim_pairs
)


def test_normalize_text():
    raw = "The team -LRB- founded in 1900 -RRB- won the cup -COLON- Gold -LSB- 1 -RSB- -LCB- note -RCB- ."
    expected = "The team ( founded in 1900 ) won the cup : Gold [ 1 ] { note } ."
    assert normalize_text(raw) == expected


def test_normalize_title():
    # NFD (ayrık) ve NFC (birleşik) karakter testi
    decomposed = unicodedata.normalize("NFD", "Simón_Bolívar")
    composed = unicodedata.normalize("NFC", "Simón_Bolívar")
    assert normalize_title(decomposed) == composed


def test_parse_wiki_lines_id_preservation():
    # 0, 2 ve 5 numaralı tümceler var; 1 ve 3 boş/yok.
    # Tümce kimlikleri asla yeniden numaralandırılmamalıdır!
    sample_lines = (
        "0\tFirst sentence .\thttp://link1\n"
        "1\t \n"
        "2\tThird sentence -LRB- note -RRB- .\n"
        "5\tSixth sentence .\thttp://link2\thttp://link3\n"
    )
    sentences = parse_wiki_lines(sample_lines)

    assert len(sentences) == 3
    assert sentences[0]["id"] == 0
    assert sentences[0]["text"] == "First sentence ."
    
    assert sentences[1]["id"] == 2
    assert sentences[1]["text"] == "Third sentence ( note ) ."
    
    assert sentences[2]["id"] == 5
    assert sentences[2]["text"] == "Sixth sentence ."


def test_extract_claim_pairs_filters_nei():
    # NOT ENOUGH INFO olan iddialar elenmeli
    claim_nei = {
        "id": 101,
        "label": "NOT ENOUGH INFO",
        "claim": "Some unverified claim.",
        "evidence": [[[1, None, None, None]]]
    }
    pairs = extract_claim_pairs(claim_nei, {"Test_Page": [{"id": 0, "text": "Sample"}]})
    assert len(pairs) == 0


def test_extract_claim_pairs_single_page():
    claim = {
        "id": 202,
        "label": "SUPPORTS",
        "claim": "Michael Jordan played basketball.",
        "evidence": [
            [[1, 10, "Michael_Jordan", 0]],
            [[2, 11, "Michael_Jordan", 2]]
        ]
    }
    pages_dict = {
        "Michael_Jordan": [
            {"id": 0, "text": "Sentence zero."},
            {"id": 1, "text": "Sentence one."},
            {"id": 2, "text": "Sentence two."}
        ]
    }
    pairs = extract_claim_pairs(claim, pages_dict)
    assert len(pairs) == 1
    p = pairs[0]
    assert p["claim_id"] == 202
    assert p["page"] == "Michael_Jordan"
    assert p["label"] == "SUPPORTS"
    assert p["gold_ids"] == [0, 2]
    assert p["multi_page"] is False
    assert len(p["sentences"]) == 3


def test_extract_claim_pairs_multi_page():
    claim = {
        "id": 303,
        "label": "REFUTES",
        "claim": "Two page claim.",
        "evidence": [
            [
                [1, 10, "Page_A", 1],
                [1, 10, "Page_B", 3]
            ]
        ]
    }
    pages_dict = {
        "Page_A": [{"id": 1, "text": "Text A"}],
        "Page_B": [{"id": 3, "text": "Text B"}]
    }
    pairs = extract_claim_pairs(claim, pages_dict)
    assert len(pairs) == 2
    pages = {p["page"] for p in pairs}
    assert pages == {"Page_A", "Page_B"}
    for p in pairs:
        assert p["multi_page"] is True


if __name__ == "__main__":
    test_normalize_text()
    test_normalize_title()
    test_parse_wiki_lines_id_preservation()
    test_extract_claim_pairs_filters_nei()
    test_extract_claim_pairs_single_page()
    test_extract_claim_pairs_multi_page()
    print("Tum birim testler basariyla gecti (6/6).")

