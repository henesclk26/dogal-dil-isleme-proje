"""
FEVER Kanıt Tümcesi Değerlendirme Modülü (src/evaluate.py)

Bu betik:
1. Model tahmin dosyasını ({pair_id: [ranked sentence_ids, ...]}) ve çiftler dosyasını (pairs_{split}.jsonl) okur.
2. Hit@k (k=1, 3, 5, 10), Frac-Recall@k ve MRR ölçütlerini hesaplar.
3. Birincil ölçüt olan Hit@5 için 1000 örneklemli bootstrap ile %95 güven aralığı üretir.
4. İki tahmin dosyası karşılaştırılırken eşleştirilmiş bootstrap hipotez testi yapar.
5. Sonuçları; tüm küme, >5 tümceli alt küme, sayfa uzunluğu kovaları, etiket ve çok sayfalı iddia kırılımlarıyla kaydeder.
"""

import sys
import json
import random
import argparse
from pathlib import Path
from typing import Dict, List, Set, Any, Tuple, Optional


def compute_pair_metrics(
    ranked_ids: List[int],
    gold_ids: List[int],
    ks: List[int] = [1, 3, 5, 10]
) -> Dict[str, float]:
    """
    Tek bir (iddia, sayfa) çifti için sıralama ölçütlerini hesaplar.
    """
    gold_set = set(gold_ids)
    metrics: Dict[str, float] = {}

    if not gold_set:
        for k in ks:
            metrics[f"hit@{k}"] = 0.0
            metrics[f"frac_recall@{k}"] = 0.0
        metrics["mrr"] = 0.0
        return metrics

    for k in ks:
        top_k = set(ranked_ids[:k])
        hits = top_k & gold_set
        metrics[f"hit@{k}"] = 1.0 if len(hits) > 0 else 0.0
        metrics[f"frac_recall@{k}"] = len(hits) / float(len(gold_set))

    # Mean Reciprocal Rank (MRR)
    first_rank: Optional[int] = None
    for rank, sid in enumerate(ranked_ids, start=1):
        if sid in gold_set:
            first_rank = rank
            break

    metrics["mrr"] = 1.0 / first_rank if first_rank is not None else 0.0
    return metrics


def bootstrap_ci(
    values: List[float],
    n_bootstraps: int = 1000,
    ci: float = 0.95,
    seed: int = 42
) -> Tuple[float, Tuple[float, float]]:
    """
    Yeniden örneklemeyle (bootstrap) %95 güven aralığı hesaplar.
    NumPy yüklüyse vektörize ve son derece hızlı çalışır.
    """
    n = len(values)
    if n == 0:
        return 0.0, (0.0, 0.0)

    mean_val = sum(values) / float(n)
    if n == 1:
        return mean_val, (mean_val, mean_val)

    try:
        import numpy as np
        arr = np.asarray(values, dtype=np.float64)
        rng = np.random.default_rng(seed)
        indices = rng.integers(0, n, size=(n_bootstraps, n))
        boot_means = np.mean(arr[indices], axis=1)
        alpha = (1.0 - ci) / 2.0
        ci_lower = float(np.percentile(boot_means, alpha * 100))
        ci_upper = float(np.percentile(boot_means, (1.0 - alpha) * 100))
        return mean_val, (ci_lower, ci_upper)
    except ImportError:
        rng = random.Random(seed)
        boot_means = []
        for _ in range(n_bootstraps):
            sample = [values[rng.randint(0, n - 1)] for _ in range(n)]
            boot_means.append(sum(sample) / float(n))
        boot_means.sort()
        alpha = (1.0 - ci) / 2.0
        low_idx = int(alpha * n_bootstraps)
        high_idx = min(int((1.0 - alpha) * n_bootstraps), n_bootstraps - 1)
        return mean_val, (boot_means[low_idx], boot_means[high_idx])


def paired_bootstrap_test(
    scores_a: List[float],
    scores_b: List[float],
    n_bootstraps: int = 1000,
    seed: int = 42
) -> Tuple[float, float]:
    """
    İki modelin eşleştirilmiş skorları arasında bootstrap farkı ve p değeri hesaplar.
    """
    assert len(scores_a) == len(scores_b), "Skor listesi uzunlukları eşit olmalıdır."
    n = len(scores_a)
    if n == 0:
        return 0.0, 1.0

    try:
        import numpy as np
        diffs = np.asarray(scores_a, dtype=np.float64) - np.asarray(scores_b, dtype=np.float64)
        obs_diff = float(np.mean(diffs))
        rng = np.random.default_rng(seed)
        indices = rng.integers(0, n, size=(n_bootstraps, n))
        boot_diffs = np.mean(diffs[indices], axis=1)
        count_extreme = np.sum(np.abs(boot_diffs - obs_diff) >= np.abs(obs_diff))
        p_val = float(count_extreme / n_bootstraps)
        return obs_diff, p_val
    except ImportError:
        diffs = [a - b for a, b in zip(scores_a, scores_b)]
        obs_diff = sum(diffs) / float(n)
        rng = random.Random(seed)
        count_extreme = 0
        for _ in range(n_bootstraps):
            boot_diff = sum(diffs[rng.randint(0, n - 1)] for _ in range(n))
            mean_boot_diff = boot_diff / float(n)
            if abs(mean_boot_diff - obs_diff) >= abs(obs_diff):
                count_extreme += 1
        return obs_diff, count_extreme / float(n_bootstraps)


def get_breakdown_name(pair: Dict[str, Any]) -> List[str]:
    """
    Bir çiftin dahil olduğu tüm kırılım kategorilerini döndürür.
    """
    categories = ["all"]
    num_sentences = len(pair.get("sentences", []))

    if num_sentences > 5:
        categories.append("sent_gt_5")

    # Sayfa uzunluğu kovaları
    if num_sentences <= 5:
        categories.append("bucket_le_5")
    elif 6 <= num_sentences <= 20:
        categories.append("bucket_6_20")
    elif 21 <= num_sentences <= 50:
        categories.append("bucket_21_50")
    else:
        categories.append("bucket_gt_50")

    # Etiket
    label = pair.get("label", "").upper()
    if label == "SUPPORTS":
        categories.append("label_supports")
    elif label == "REFUTES":
        categories.append("label_refutes")

    # Çok sayfalı kanıt
    if pair.get("multi_page", False):
        categories.append("multi_page_true")
    else:
        categories.append("multi_page_false")

    return categories


def evaluate_predictions(
    predictions: Dict[str, List[int]],
    pairs: List[Dict[str, Any]],
    n_bootstraps: int = 1000,
    seed: int = 42
) -> Dict[str, Any]:
    """
    Tahminleri verilen çiftler üzerinde değerlendirir ve kırılımları hesaplar.
    """
    ks = [1, 3, 5, 10]
    breakdown_data: Dict[str, Dict[str, List[float]]] = {}

    for pair in pairs:
        pair_id = pair["pair_id"]
        gold_ids = pair.get("gold_ids", [])
        
        ranked_sents = predictions.get(pair_id, [])
        # Eşitlik veya eksik durumunda deterministik sıralama
        m = compute_pair_metrics(ranked_sents, gold_ids, ks=ks)

        categories = get_breakdown_name(pair)
        for cat in categories:
            if cat not in breakdown_data:
                breakdown_data[cat] = {
                    f"hit@{k}": [] for k in ks
                }
                breakdown_data[cat].update({
                    f"frac_recall@{k}": [] for k in ks
                })
                breakdown_data[cat]["mrr"] = []

            for key, val in m.items():
                breakdown_data[cat][key].append(val)

    # Özet metrikleri derle
    breakdowns_summary: Dict[str, Any] = {}
    for cat, metrics_dict in breakdown_data.items():
        count = len(metrics_dict["hit@5"])
        if count == 0:
            continue

        cat_summary: Dict[str, Any] = {"count": count, "metrics": {}}
        for metric_name, val_list in metrics_dict.items():
            mean_score = sum(val_list) / float(count)
            cat_summary["metrics"][metric_name] = round(mean_score, 4)

        # Hit@5 için %95 Güven Aralığı
        _, (ci_low, ci_high) = bootstrap_ci(
            metrics_dict["hit@5"], n_bootstraps=n_bootstraps, ci=0.95, seed=seed
        )
        cat_summary["ci_95"] = {
            "hit@5": [round(ci_low, 4), round(ci_high, 4)]
        }
        breakdowns_summary[cat] = cat_summary

    primary_hit5 = breakdowns_summary["all"]["metrics"]["hit@5"]
    primary_ci = breakdowns_summary["all"]["ci_95"]["hit@5"]

    return {
        "primary_metric": "hit@5",
        "primary_score": primary_hit5,
        "primary_ci_95": primary_ci,
        "breakdowns": breakdowns_summary
    }


def main():
    parser = argparse.ArgumentParser(description="FEVER Tahmin Değerlendirme Betiği")
    parser.add_argument("--predictions", type=str, required=True, help="Tahmin JSON dosyası")
    parser.add_argument("--pairs", type=str, required=True, help="Çiftler JSONL dosyası")
    parser.add_argument("--output", type=str, default="", help="Çıktı JSON dosyası yolu")
    parser.add_argument("--compare_with", type=str, default="", help="Karşılaştırılacak ikinci model tahmin dosyası")
    parser.add_argument("--n_bootstraps", type=int, default=1000, help="Bootstrap örneklem sayısı")
    parser.add_argument("--seed", type=int, default=42, help="Rastgele tohum değeri")
    args = parser.parse_args()

    pred_path = Path(args.predictions).resolve()
    pairs_path = Path(args.pairs).resolve()

    with open(pred_path, "r", encoding="utf-8") as f:
        predictions = json.load(f)

    pairs = []
    with open(pairs_path, "r", encoding="utf-8") as f:
        for line in f:
            pairs.append(json.loads(line))

    results = evaluate_predictions(
        predictions, pairs, n_bootstraps=args.n_bootstraps, seed=args.seed
    )

    if args.compare_with:
        with open(args.compare_with, "r", encoding="utf-8") as f:
            preds_b = json.load(f)

        # Eşleştirilmiş Hit@5 skorları
        scores_a = [
            compute_pair_metrics(predictions.get(p["pair_id"], []), p["gold_ids"])["hit@5"]
            for p in pairs
        ]
        scores_b = [
            compute_pair_metrics(preds_b.get(p["pair_id"], []), p["gold_ids"])["hit@5"]
            for p in pairs
        ]
        diff, p_val = paired_bootstrap_test(scores_a, scores_b, n_bootstraps=args.n_bootstraps, seed=args.seed)
        results["comparison"] = {
            "model_b": args.compare_with,
            "hit@5_difference": round(diff, 4),
            "p_value": round(p_val, 5)
        }

    if args.output:
        out_path = Path(args.output).resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"Sonuçlar kaydedildi: {out_path}")
    else:
        print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
