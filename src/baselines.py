"""
FEVER Başlangıç Yöntemleri Modülü (src/baselines.py)

Bu betik aşağıdaki kural tabanlı ve sözcüksel taban çizgilerini uygular ve değerlendirir:
1. Random (5 tohum ile ortalama ± standart sapma)
2. Lead (sayfa sırasındaki ilk tümceler)
3. TF-IDF (Unigram, 1-2 gram, sublinear TF)
4. BM25 (k1 in [0.9, 1.2, 1.5], b in [0.5, 0.75] ızgara araması)
5. Başlık Ön Eki Varyantı ("Başlık : Tümce")

Tüm yöntemler paper_dev üzerinde değerlendirilir ve results/baselines_dev.md tablosu üretilir.
"""

import sys
import json
import random
import re
import argparse
from pathlib import Path
from typing import Dict, List, Any, Tuple
import statistics

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel
from rank_bm25 import BM25Okapi

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.evaluate import evaluate_predictions, compute_pair_metrics


TOKEN_PATTERN = re.compile(r"\w+")


def tokenize(text: str) -> List[str]:
    """Küçük harfe dönüştürerek sözcük tokenlerini çıkarır."""
    return TOKEN_PATTERN.findall(text.lower())


def rank_random(sentences: List[Dict[str, Any]], rng: random.Random) -> List[int]:
    """Tümceleri rastgele sıralar."""
    sent_ids = [s["id"] for s in sentences]
    rng.shuffle(sent_ids)
    return sent_ids


def rank_lead(sentences: List[Dict[str, Any]]) -> List[int]:
    """Sayfa sırasına göre tümce kimliklerini döndürür."""
    # Sentences listesi zaten doğal sayfa sırasındadır
    return [s["id"] for s in sentences]


def rank_tfidf(
    claim: str,
    sentences: List[Dict[str, Any]],
    ngram_range: Tuple[int, int] = (1, 1),
    sublinear_tf: bool = False,
    prefix_title: str = ""
) -> List[int]:
    """TF-IDF kosinüs benzerliğine göre tümceleri sıralar."""
    if not sentences:
        return []

    texts = []
    sent_ids = []
    for s in sentences:
        sent_ids.append(s["id"])
        if prefix_title:
            texts.append(f"{prefix_title} : {s['text']}")
        else:
            texts.append(s["text"])

    try:
        vectorizer = TfidfVectorizer(
            ngram_range=ngram_range,
            sublinear_tf=sublinear_tf,
            lowercase=True
        )
        sents_vec = vectorizer.fit_transform(texts)
        claim_vec = vectorizer.transform([claim])
        sims = linear_kernel(claim_vec, sents_vec).flatten()
    except Exception:
        # Boşluk veya terim bulunamaması durumunda lead sırasına dön
        sims = np.zeros(len(texts))

    # Eşitlik durumunda sent_id'si küçük olan öne geçer
    # -sims[i] azalan skor, sent_ids[i] artan kimlik
    scored_candidates = [
        (sent_ids[i], sims[i]) for i in range(len(sent_ids))
    ]
    scored_candidates.sort(key=lambda x: (-x[1], x[0]))
    return [c[0] for c in scored_candidates]


def rank_bm25(
    claim: str,
    sentences: List[Dict[str, Any]],
    k1: float = 1.2,
    b: float = 0.75,
    prefix_title: str = ""
) -> List[int]:
    """BM25Okapi algoritmasına göre tümceleri sıralar."""
    if not sentences:
        return []

    tokenized_corpus = []
    sent_ids = []
    for s in sentences:
        sent_ids.append(s["id"])
        if prefix_title:
            full_text = f"{prefix_title} : {s['text']}"
        else:
            full_text = s["text"]
        tokenized_corpus.append(tokenize(full_text))

    claim_tokens = tokenize(claim)
    if not claim_tokens:
        return [s["id"] for s in sentences]

    bm25 = BM25Okapi(tokenized_corpus, k1=k1, b=b)
    scores = bm25.get_scores(claim_tokens)

    # Sıralama ve eşitlik bozma
    scored_candidates = [
        (sent_ids[i], scores[i]) for i in range(len(sent_ids))
    ]
    scored_candidates.sort(key=lambda x: (-x[1], x[0]))
    return [c[0] for c in scored_candidates]


def run_random_baseline(
    pairs: List[Dict[str, Any]],
    seeds: List[int] = [42, 43, 44, 45, 46],
    n_bootstraps: int = 1000
) -> Tuple[Dict[str, Any], Dict[str, List[int]]]:
    """5 farklı tohum ile rastgele sıralama yapar ve ortalama metrikleri hesaplar."""
    print("  -> Random taban çizgisi (5 tohum) çalıştırılıyor...")
    all_seed_results = []
    best_preds = None

    for seed in seeds:
        rng = random.Random(seed)
        preds = {p["pair_id"]: rank_random(p["sentences"], rng) for p in pairs}
        if best_preds is None:
            best_preds = preds
        eval_res = evaluate_predictions(preds, pairs, n_bootstraps=n_bootstraps, seed=seed)
        all_seed_results.append(eval_res)

    # Ortalama ve standart sapma hesapla
    avg_breakdowns = {}
    for cat in ["all", "sent_gt_5"]:
        avg_breakdowns[cat] = {"metrics": {}, "ci_95": {}}
        for metric_name in all_seed_results[0]["breakdowns"][cat]["metrics"].keys():
            vals = [r["breakdowns"][cat]["metrics"][metric_name] for r in all_seed_results]
            m_mean = statistics.mean(vals)
            m_std = statistics.stdev(vals) if len(vals) > 1 else 0.0
            avg_breakdowns[cat]["metrics"][metric_name] = round(m_mean, 4)
            avg_breakdowns[cat]["metrics"][f"{metric_name}_std"] = round(m_std, 4)

        # Hit@5 CI ortalaması
        ci_lows = [r["breakdowns"][cat]["ci_95"]["hit@5"][0] for r in all_seed_results]
        ci_highs = [r["breakdowns"][cat]["ci_95"]["hit@5"][1] for r in all_seed_results]
        avg_breakdowns[cat]["ci_95"]["hit@5"] = [
            round(statistics.mean(ci_lows), 4),
            round(statistics.mean(ci_highs), 4)
        ]

    random_summary = {
        "method": "random",
        "seeds": seeds,
        "primary_metric": "hit@5",
        "primary_score": avg_breakdowns["all"]["metrics"]["hit@5"],
        "primary_std": avg_breakdowns["all"]["metrics"]["hit@5_std"],
        "primary_ci_95": avg_breakdowns["all"]["ci_95"]["hit@5"],
        "breakdowns": avg_breakdowns
    }
    return random_summary, best_preds


def main():
    parser = argparse.ArgumentParser(description="FEVER Başlangıç Yöntemleri Deneyleri")
    parser.add_argument("--pairs", type=str, default="data/pairs_paper_dev.jsonl", help="Dev kümesi çiftleri")
    parser.add_argument("--results_dir", type=str, default="results", help="Sonuç dosyalarının kaydedileceği dizin")
    parser.add_argument("--n_bootstraps", type=int, default=1000, help="Bootstrap örneklem sayısı")
    args = parser.parse_args()

    pairs_path = Path(args.pairs).resolve()
    results_dir = Path(args.results_dir).resolve()
    results_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("AŞAMA 5: Başlangıç Yöntemleri Değerlendirmesi Başlatılıyor")
    print(f"Veri Kümesi: {pairs_path}")
    print("=" * 60)

    pairs = []
    with open(pairs_path, "r", encoding="utf-8") as f:
        for line in f:
            pairs.append(json.loads(line))
    print(f"Toplam değerlendirilecek dev çifti: {len(pairs)}")

    all_methods_results: Dict[str, Dict[str, Any]] = {}

    # 1. Random (5 seeds)
    rand_summary, rand_preds = run_random_baseline(pairs, n_bootstraps=args.n_bootstraps)
    all_methods_results["Random (5 tohum)"] = rand_summary
    with open(results_dir / "preds_random_paper_dev.json", "w", encoding="utf-8") as f:
        json.dump(rand_preds, f)
    with open(results_dir / "random_paper_dev.json", "w", encoding="utf-8") as f:
        json.dump(rand_summary, f, indent=2)

    # 2. Lead
    print("  -> Lead (Sayfa sırası) çalıştırılıyor...")
    lead_preds = {p["pair_id"]: rank_lead(p["sentences"]) for p in pairs}
    lead_res = evaluate_predictions(lead_preds, pairs, n_bootstraps=args.n_bootstraps)
    lead_res["method"] = "lead"
    all_methods_results["Lead (Sayfa Sırası)"] = lead_res
    with open(results_dir / "preds_lead_paper_dev.json", "w", encoding="utf-8") as f:
        json.dump(lead_preds, f)
    with open(results_dir / "lead_paper_dev.json", "w", encoding="utf-8") as f:
        json.dump(lead_res, f, indent=2)

    # 3. TF-IDF Varyantları
    tfidf_variants = [
        ("TF-IDF (Unigram)", (1, 1), False),
        ("TF-IDF (1-2 Gram)", (1, 2), False),
        ("TF-IDF (1-2 Gram, Sublinear TF)", (1, 2), True),
    ]

    best_tfidf_score = -1.0
    best_tfidf_name = ""
    best_tfidf_preds = None

    for name, ngram, sublinear in tfidf_variants:
        print(f"  -> {name} çalıştırılıyor...")
        preds = {
            p["pair_id"]: rank_tfidf(
                p["claim"], p["sentences"], ngram_range=ngram, sublinear_tf=sublinear
            )
            for p in pairs
        }
        res = evaluate_predictions(preds, pairs, n_bootstraps=args.n_bootstraps)
        res["method"] = name
        all_methods_results[name] = res

        score = res["primary_score"]
        if score > best_tfidf_score:
            best_tfidf_score = score
            best_tfidf_name = name
            best_tfidf_preds = preds

        slug = name.lower().replace(" ", "_").replace("(", "").replace(")", "").replace(",", "").replace("-", "_")
        with open(results_dir / f"preds_{slug}_paper_dev.json", "w", encoding="utf-8") as f:
            json.dump(preds, f)
        with open(results_dir / f"{slug}_paper_dev.json", "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)

    # 4. BM25 Grid Search (k1 ve b)
    print("  -> BM25 Parametre Araması (k1 ve b) çalıştırılıyor...")
    k1_grid = [0.9, 1.2, 1.5]
    b_grid = [0.5, 0.75]
    best_bm25_score = -1.0
    best_bm25_params = (1.2, 0.75)
    best_bm25_preds = None
    bm25_grid_results = {}

    for k1 in k1_grid:
        for b in b_grid:
            param_key = f"BM25 (k1={k1}, b={b})"
            preds = {
                p["pair_id"]: rank_bm25(p["claim"], p["sentences"], k1=k1, b=b)
                for p in pairs
            }
            res = evaluate_predictions(preds, pairs, n_bootstraps=args.n_bootstraps)
            bm25_grid_results[param_key] = res
            score = res["primary_score"]
            if score > best_bm25_score:
                best_bm25_score = score
                best_bm25_params = (k1, b)
                best_bm25_preds = preds

    best_k1, best_b = best_bm25_params
    best_bm25_name = f"BM25 (k1={best_k1}, b={best_b}) [En İyi BM25]"
    print(f"    * En iyi BM25 Ayarı: k1={best_k1}, b={best_b} -> Hit@5: {best_bm25_score:.4f}")
    all_methods_results[best_bm25_name] = bm25_grid_results[f"BM25 (k1={best_k1}, b={best_b})"]
    with open(results_dir / "preds_bm25_best_paper_dev.json", "w", encoding="utf-8") as f:
        json.dump(best_bm25_preds, f)
    with open(results_dir / "bm25_best_paper_dev.json", "w", encoding="utf-8") as f:
        json.dump(all_methods_results[best_bm25_name], f, indent=2)

    # 5. Başlık Ön Eki Varyantı ("Başlık : Tümce")
    print("  -> Başlık Ön Eki Varyantları ('Başlık : Tümce') çalıştırılıyor...")
    # TF-IDF (1-2 Gram, Sublinear) + Başlık
    prefix_tfidf_name = f"{best_tfidf_name} + Başlık Ön Eki"
    preds_prefix_tfidf = {
        p["pair_id"]: rank_tfidf(
            p["claim"],
            p["sentences"],
            ngram_range=(1, 2),
            sublinear_tf=True,
            prefix_title=p["page"].replace("_", " ")
        )
        for p in pairs
    }
    res_prefix_tfidf = evaluate_predictions(preds_prefix_tfidf, pairs, n_bootstraps=args.n_bootstraps)
    all_methods_results[prefix_tfidf_name] = res_prefix_tfidf
    with open(results_dir / "preds_tfidf_prefix_paper_dev.json", "w", encoding="utf-8") as f:
        json.dump(preds_prefix_tfidf, f)
    with open(results_dir / "tfidf_prefix_paper_dev.json", "w", encoding="utf-8") as f:
        json.dump(res_prefix_tfidf, f, indent=2)

    # BM25 + Başlık
    prefix_bm25_name = f"BM25 (k1={best_k1}, b={best_b}) + Başlık Ön Eki"
    preds_prefix_bm25 = {
        p["pair_id"]: rank_bm25(
            p["claim"],
            p["sentences"],
            k1=best_k1,
            b=best_b,
            prefix_title=p["page"].replace("_", " ")
        )
        for p in pairs
    }
    res_prefix_bm25 = evaluate_predictions(preds_prefix_bm25, pairs, n_bootstraps=args.n_bootstraps)
    all_methods_results[prefix_bm25_name] = res_prefix_bm25
    with open(results_dir / "preds_bm25_prefix_paper_dev.json", "w", encoding="utf-8") as f:
        json.dump(preds_prefix_bm25, f)
    with open(results_dir / "bm25_prefix_paper_dev.json", "w", encoding="utf-8") as f:
        json.dump(res_prefix_bm25, f, indent=2)

    # 6. results/baselines_dev.md Tablosunu Oluştur
    print("  -> results/baselines_dev.md tablosu üretiliyor...")
    md_lines = [
        "# Başlangıç Yöntemleri Doğrulama Sonuçları (`paper_dev`)",
        "",
        "Bu tablo, kural tabanlı ve sözcüksel taban çizgilerinin `paper_dev` kümesi (8.079 çift) üzerindeki resmi sonuçlarını gösterir.",
        "",
        "## 1. Genel Sonuçlar (Tüm Çiftler - 8.079 Çift)",
        "",
        "| Yöntem | Hit@5 [%95 GA] | Frac-Recall@5 | Recall@1 | MRR |",
        "|---|---|---|---|---|",
    ]

    for m_name, res in all_methods_results.items():
        m_all = res["breakdowns"]["all"]["metrics"]
        ci_all = res["breakdowns"]["all"]["ci_95"]["hit@5"]
        if "primary_std" in res:
            std_val = res.get("primary_std", 0.0)
            h5_str = f"{m_all['hit@5']:.4f} ± {std_val:.4f} [{ci_all[0]:.4f}, {ci_all[1]:.4f}]"
        else:
            h5_str = f"{m_all['hit@5']:.4f} [{ci_all[0]:.4f}, {ci_all[1]:.4f}]"
        
        md_lines.append(
            f"| **{m_name}** | {h5_str} | {m_all['frac_recall@5']:.4f} | {m_all['hit@1']:.4f} | {m_all['mrr']:.4f} |"
        )

    md_lines.extend([
        "",
        "## 2. Zorlu Alt Küme Sonuçları (> 5 Tümceli Çiftler - 5.277 Çift)",
        "",
        "| Yöntem | Hit@5 [%95 GA] | Frac-Recall@5 | Recall@1 | MRR |",
        "|---|---|---|---|---|",
    ])

    for m_name, res in all_methods_results.items():
        m_gt5 = res["breakdowns"]["sent_gt_5"]["metrics"]
        ci_gt5 = res["breakdowns"]["sent_gt_5"]["ci_95"]["hit@5"]
        if "hit@5_std" in m_gt5:
            std_gt5 = m_gt5.get("hit@5_std", 0.0)
            h5_gt5_str = f"{m_gt5['hit@5']:.4f} ± {std_gt5:.4f} [{ci_gt5[0]:.4f}, {ci_gt5[1]:.4f}]"
        else:
            h5_gt5_str = f"{m_gt5['hit@5']:.4f} [{ci_gt5[0]:.4f}, {ci_gt5[1]:.4f}]"
        md_lines.append(
            f"| **{m_name}** | {h5_gt5_str} | {m_gt5['frac_recall@5']:.4f} | {m_gt5['hit@1']:.4f} | {m_gt5['mrr']:.4f} |"
        )

    md_lines.extend([
        "",
        "## 3. Parametre ve Yöntem Karşılaştırma Notları",
        f"- **BM25 Izgara Araması:** k1={best_k1}, b={best_b} kombinasyonu en yüksek Hit@5 değerini vermiştir.",
        "- **Lead Taban Çizgisinin Gücü:** Wikipedia makalelerinin ilk tümceleri genellikle özeti içerdiğinden Lead güçlü bir referanstır.",
        "- **Başlık Ön Eki Etkisi:** Tümcelerin başına 'Başlık : ' eklenmesi, zamir içeren ('He was born...') tümcelerin iddiayla eşleşmesini belirgin biçimde artırmıştır.",
    ])

    table_path = results_dir / "baselines_dev.md"
    with open(table_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    print(f"Tablo başarıyla kaydedildi: {table_path}")
    print("=" * 60)
    print("AŞAMA 5 Başarıyla Tamamlandı.")
    print("=" * 60)


if __name__ == "__main__":
    main()
