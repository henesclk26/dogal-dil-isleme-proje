"""
Birim Testleri: Değerlendirme Modülü (src/evaluate.py)

Sentetik çiftler ve tahminler üzerinde Hit@k, Frac-Recall@k, MRR,
kırılımlar ve bootstrap hesaplamalarının doğruluğunu test eder.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluate import (
    compute_pair_metrics,
    evaluate_predictions,
    bootstrap_ci,
    paired_bootstrap_test
)


def test_compute_pair_metrics():
    # Örnek 1: İlk sırada doğru tahmin
    gold_1 = [2, 5]
    pred_1 = [2, 1, 0, 3, 4, 5]
    m1 = compute_pair_metrics(pred_1, gold_1, ks=[1, 3, 5, 10])
    
    assert m1["hit@1"] == 1.0
    assert m1["hit@3"] == 1.0
    assert m1["hit@5"] == 1.0
    assert m1["frac_recall@1"] == 0.5   # 2 bulundu, 5 bulunamadı (1/2)
    assert m1["frac_recall@5"] == 0.5   # ilk 5'te [2, 1, 0, 3, 4] sadece 2 var
    assert m1["mrr"] == 1.0             # rank 1 -> 1/1 = 1.0

    # Örnek 2: 4. sırada doğru tahmin
    gold_2 = [3]
    pred_2 = [0, 1, 2, 3, 4]
    m2 = compute_pair_metrics(pred_2, gold_2, ks=[1, 3, 5, 10])
    
    assert m2["hit@1"] == 0.0
    assert m2["hit@3"] == 0.0
    assert m2["hit@5"] == 1.0
    assert m2["frac_recall@5"] == 1.0
    assert m2["mrr"] == 0.25            # rank 4 -> 1/4 = 0.25

    # Örnek 3: İlk 5'te yok, 6. sırada var
    gold_3 = [9]
    pred_3 = [0, 1, 2, 3, 4, 9]
    m3 = compute_pair_metrics(pred_3, gold_3, ks=[1, 3, 5, 10])
    assert m3["hit@1"] == 0.0
    assert m3["hit@5"] == 0.0
    assert m3["hit@10"] == 1.0
    assert m3["mrr"] == 1.0 / 6.0


def test_evaluate_predictions_and_breakdowns():
    pairs = [
        {
            "pair_id": "p1",
            "claim_id": 1,
            "label": "SUPPORTS",
            "gold_ids": [0],
            "multi_page": False,
            "sentences": [{"id": i, "text": f"s{i}"} for i in range(4)] # <= 5
        },
        {
            "pair_id": "p2",
            "claim_id": 2,
            "label": "REFUTES",
            "gold_ids": [5],
            "multi_page": True,
            "sentences": [{"id": i, "text": f"s{i}"} for i in range(12)] # 6-20
        }
    ]
    predictions = {
        "p1": [0, 1, 2, 3],       # Hit@5 = 1.0, MRR = 1.0
        "p2": [1, 2, 3, 4, 5, 6]  # Hit@5 = 1.0, MRR = 0.2 (rank 5)
    }

    results = evaluate_predictions(predictions, pairs, n_bootstraps=50, seed=42)
    
    # Genel metrikler
    all_metrics = results["breakdowns"]["all"]["metrics"]
    assert all_metrics["hit@5"] == 1.0
    assert round(all_metrics["mrr"], 2) == 0.60  # (1.0 + 0.2) / 2 = 0.60
    
    # Kırılım kontrolleri
    assert "sent_gt_5" in results["breakdowns"]
    assert results["breakdowns"]["sent_gt_5"]["count"] == 1
    assert results["breakdowns"]["bucket_le_5"]["count"] == 1
    assert results["breakdowns"]["label_supports"]["count"] == 1
    assert results["breakdowns"]["label_refutes"]["count"] == 1


def test_bootstrap_ci():
    values = [1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0]
    mean_val, (low, high) = bootstrap_ci(values, n_bootstraps=200, ci=0.95, seed=42)
    assert 0.0 <= low <= mean_val <= high <= 1.0


def test_paired_bootstrap():
    # Model A her örnekte 1, Model B her örnekte 0
    scores_a = [1.0] * 50
    scores_b = [0.0] * 50
    diff, p_val = paired_bootstrap_test(scores_a, scores_b, n_bootstraps=200, seed=42)
    assert diff == 1.0
    assert p_val < 0.05


if __name__ == "__main__":
    test_compute_pair_metrics()
    test_evaluate_predictions_and_breakdowns()
    test_bootstrap_ci()
    test_paired_bootstrap()
    print("Tum degerlendirme birim testleri basariyla gecti (4/4).")
