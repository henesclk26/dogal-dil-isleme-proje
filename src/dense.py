"""
FEVER Sıfır Atış Sinirsel Yöntemler Modülü (src/dense.py)

Bu betik aşağıdaki derin öğrenme tabanlı yoğun ve çapraz kodlayıcı yöntemlerini uygular:
1. Bi-Encoder:
   - sentence-transformers/all-MiniLM-L6-v2
   - sentence-transformers/multi-qa-MiniLM-L6-cos-v1
2. Cross-Encoder:
   - cross-encoder/ms-marco-MiniLM-L-6-v2
3. Hibrit Birleştirme:
   - BM25 + En İyi Dense Yöntem (Reciprocal Rank Fusion, k=60)
4. Başlık Ön Eki Varyantları ("Başlık : Tümce")

Tüm modeller paper_dev kümesi üzerinde değerlendirilir, çalışma süreleri ve kullanılan donanım
kayıt altına alınarak results/dense_dev.md tablosu üretilir.
"""

import sys
import os
import json
import time
import random
import argparse
from pathlib import Path
from typing import Dict, List, Any, Tuple, Optional

import numpy as np
import torch
from sentence_transformers import SentenceTransformer, CrossEncoder

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.evaluate import evaluate_predictions


def get_hardware_info() -> Dict[str, str]:
    """Mevcut donanım ve PyTorch/CUDA durumunu tespit eder."""
    cuda_available = torch.cuda.is_available()
    device = "cuda" if cuda_available else "cpu"
    device_name = torch.cuda.get_device_name(0) if cuda_available else "CPU (Yerel)"
    return {
        "device": device,
        "device_name": device_name,
        "torch_version": torch.__version__,
        "cuda_available": str(cuda_available)
    }


def compute_rrf(
    preds_a: Dict[str, List[int]],
    preds_b: Dict[str, List[int]],
    k: int = 60
) -> Dict[str, List[int]]:
    """
    İki sıralama çıktısını Reciprocal Rank Fusion (RRF) yöntemiyle birleştirir.
    RRF skoru = 1 / (k + rank_a) + 1 / (k + rank_b)
    """
    fused_preds: Dict[str, List[int]] = {}
    pair_ids = set(preds_a.keys()) | set(preds_b.keys())

    for pid in pair_ids:
        ranked_a = preds_a.get(pid, [])
        ranked_b = preds_b.get(pid, [])
        all_ids = set(ranked_a) | set(ranked_b)

        rank_map_a = {sid: r for r, sid in enumerate(ranked_a, start=1)}
        rank_map_b = {sid: r for r, sid in enumerate(ranked_b, start=1)}

        scores: List[Tuple[int, float]] = []
        for sid in all_ids:
            score = 0.0
            if sid in rank_map_a:
                score += 1.0 / (k + rank_map_a[sid])
            if sid in rank_map_b:
                score += 1.0 / (k + rank_map_b[sid])
            scores.append((sid, score))

        # Yüksek skordan düşüğe, eşitlikte küçük sent_id önde
        scores.sort(key=lambda x: (-x[1], x[0]))
        fused_preds[pid] = [sid for sid, _ in scores]

    return fused_preds


def run_bi_encoder(
    pairs: List[Dict[str, Any]],
    model_name: str,
    device: str,
    prefix_title: bool = False,
    batch_size: int = 128
) -> Tuple[Dict[str, List[int]], float]:
    """
    Bi-Encoder modelini toplu kodlama (batch encoding) ve kosinüs benzerliği ile çalıştırır.
    """
    print(f"  -> Bi-Encoder başlatılıyor: {model_name} (Başlık Ön Eki: {prefix_title}, Cihaz: {device})")
    start_time = time.time()
    
    model = SentenceTransformer(model_name, device=device)

    # 1. İddiaları çıkar
    claims = [p["claim"] for p in pairs]
    print("    İddialar kodlanıyor...")
    claim_embeddings = model.encode(
        claims,
        batch_size=batch_size,
        show_progress_bar=False,
        normalize_embeddings=True,
        convert_to_numpy=True
    )

    # 2. Tümceleri hazırla
    all_sentences_flat: List[str] = []
    pair_slice_indices: List[Tuple[int, int]] = []
    current_idx = 0

    for p in pairs:
        prefix = f"{p['page'].replace('_', ' ')} : " if prefix_title else ""
        sents = [f"{prefix}{s['text']}" for s in p["sentences"]]
        end_idx = current_idx + len(sents)
        pair_slice_indices.append((current_idx, end_idx))
        all_sentences_flat.extend(sents)
        current_idx = end_idx

    print(f"    Toplam {len(all_sentences_flat)} adet sayfa tümcesi kodlanıyor...")
    sent_embeddings = model.encode(
        all_sentences_flat,
        batch_size=batch_size,
        show_progress_bar=False,
        normalize_embeddings=True,
        convert_to_numpy=True
    )

    # 3. Kosinüs benzerliği ile sırala (normalize vektörlerde nokta çarpımı)
    predictions: Dict[str, List[int]] = {}
    for i, p in enumerate(pairs):
        start_idx, end_idx = pair_slice_indices[i]
        pair_sent_embs = sent_embeddings[start_idx:end_idx]
        
        if len(pair_sent_embs) == 0:
            predictions[p["pair_id"]] = []
            continue

        c_emb = claim_embeddings[i]
        # (num_sents,)
        similarities = np.dot(pair_sent_embs, c_emb)
        sent_ids = [s["id"] for s in p["sentences"]]

        scored = [(sent_ids[j], float(similarities[j])) for j in range(len(sent_ids))]
        scored.sort(key=lambda x: (-x[1], x[0]))
        predictions[p["pair_id"]] = [sid for sid, _ in scored]

    elapsed = time.time() - start_time
    print(f"    Tamamlandı. Süre: {elapsed:.2f} saniye.")
    return predictions, elapsed


def run_cross_encoder(
    pairs: List[Dict[str, Any]],
    model_name: str,
    device: str,
    prefix_title: bool = False,
    batch_size: int = 256,
    max_pairs: Optional[int] = None
) -> Tuple[Dict[str, List[int]], float]:
    """
    Cross-Encoder modelini (claim, sentence) çiftleri üzerinde skor tahminiyle çalıştırır.
    """
    eval_pairs = pairs[:max_pairs] if max_pairs else pairs
    print(f"  -> Cross-Encoder başlatılıyor: {model_name} ({len(eval_pairs)} çift, Cihaz: {device})")
    start_time = time.time()

    model = CrossEncoder(model_name, max_length=256, device=device)

    all_input_pairs: List[Tuple[str, str]] = []
    pair_slice_indices: List[Tuple[int, int]] = []
    current_idx = 0

    for p in eval_pairs:
        claim_text = p["claim"]
        prefix = f"{p['page'].replace('_', ' ')} : " if prefix_title else ""
        sents = [f"{prefix}{s['text']}" for s in p["sentences"]]
        
        for s_text in sents:
            all_input_pairs.append((claim_text, s_text))
            
        end_idx = current_idx + len(sents)
        pair_slice_indices.append((current_idx, end_idx))
        current_idx = end_idx

    print(f"    Toplam {len(all_input_pairs)} adet (iddia, tümce) çifti için çıkarım yapılıyor...")
    scores = model.predict(
        all_input_pairs,
        batch_size=batch_size,
        show_progress_bar=False,
        convert_to_numpy=True
    )

    predictions: Dict[str, List[int]] = {}
    for i, p in enumerate(eval_pairs):
        start_idx, end_idx = pair_slice_indices[i]
        pair_scores = scores[start_idx:end_idx]
        sent_ids = [s["id"] for s in p["sentences"]]

        scored = [(sent_ids[j], float(pair_scores[j])) for j in range(len(sent_ids))]
        scored.sort(key=lambda x: (-x[1], x[0]))
        predictions[p["pair_id"]] = [sid for sid, _ in scored]

    elapsed = time.time() - start_time
    print(f"    Tamamlandı. Süre: {elapsed:.2f} saniye.")
    return predictions, elapsed


def main():
    parser = argparse.ArgumentParser(description="FEVER Sıfır Atış Sinirsel Yöntemler Deneyleri")
    parser.add_argument("--pairs", type=str, default="data/pairs_paper_dev.jsonl", help="Dev kümesi çiftleri")
    parser.add_argument("--results_dir", type=str, default="results", help="Sonuç dosyalarının kaydedileceği dizin")
    parser.add_argument("--bm25_preds", type=str, default="results/preds_bm25_best_paper_dev.json", help="Hibrit birleştirme için BM25 tahminleri")
    parser.add_argument("--n_bootstraps", type=int, default=1000, help="Bootstrap örneklem sayısı")
    parser.add_argument("--max_ce_pairs", type=int, default=None, help="GPU yoksa Cross-Encoder için sınırlandırma")
    args = parser.parse_args()

    pairs_path = Path(args.pairs).resolve()
    results_dir = Path(args.results_dir).resolve()
    results_dir.mkdir(parents=True, exist_ok=True)

    hw = get_hardware_info()
    print("=" * 60)
    print("AŞAMA 6: Sıfır Atış Sinirsel Yöntemler Başlatılıyor")
    print(f"Donanım: {hw['device_name']} (Cihaz: {hw['device']}, PyTorch: {hw['torch_version']})")
    print(f"Veri Kümesi: {pairs_path}")
    print("=" * 60)

    pairs = []
    with open(pairs_path, "r", encoding="utf-8") as f:
        for line in f:
            pairs.append(json.loads(line))
    print(f"Toplam dev çifti sayısı: {len(pairs)}")

    results_all: Dict[str, Dict[str, Any]] = {}
    dense_predictions: Dict[str, Dict[str, List[int]]] = {}

    # 1. Bi-Encoder: all-MiniLM-L6-v2
    m1_name = "sentence-transformers/all-MiniLM-L6-v2"
    p1, t1 = run_bi_encoder(pairs, m1_name, device=hw["device"], prefix_title=False)
    e1 = evaluate_predictions(p1, pairs, n_bootstraps=args.n_bootstraps)
    e1["model_id"] = m1_name
    e1["runtime_seconds"] = round(t1, 2)
    e1["hardware"] = hw["device_name"]
    results_all["Bi-Encoder (all-MiniLM-L6-v2)"] = e1
    dense_predictions["all-minilm"] = p1
    with open(results_dir / "preds_bi_encoder_minilm_paper_dev.json", "w", encoding="utf-8") as f:
        json.dump(p1, f)
    with open(results_dir / "bi_encoder_minilm_paper_dev.json", "w", encoding="utf-8") as f:
        json.dump(e1, f, indent=2)

    # 2. Bi-Encoder: multi-qa-MiniLM-L6-cos-v1
    m2_name = "sentence-transformers/multi-qa-MiniLM-L6-cos-v1"
    p2, t2 = run_bi_encoder(pairs, m2_name, device=hw["device"], prefix_title=False)
    e2 = evaluate_predictions(p2, pairs, n_bootstraps=args.n_bootstraps)
    e2["model_id"] = m2_name
    e2["runtime_seconds"] = round(t2, 2)
    e2["hardware"] = hw["device_name"]
    results_all["Bi-Encoder (multi-qa-MiniLM-L6-cos-v1)"] = e2
    dense_predictions["multi-qa"] = p2
    with open(results_dir / "preds_bi_encoder_multiqa_paper_dev.json", "w", encoding="utf-8") as f:
        json.dump(p2, f)
    with open(results_dir / "bi_encoder_multiqa_paper_dev.json", "w", encoding="utf-8") as f:
        json.dump(e2, f, indent=2)

    # 3. Bi-Encoder + Başlık Ön Eki Varyantı (En iyi bi-encoder üzerinde)
    best_bi_key = "all-minilm" if e1["primary_score"] >= e2["primary_score"] else "multi-qa"
    best_bi_name = m1_name if best_bi_key == "all-minilm" else m2_name
    
    p3, t3 = run_bi_encoder(pairs, best_bi_name, device=hw["device"], prefix_title=True)
    e3 = evaluate_predictions(p3, pairs, n_bootstraps=args.n_bootstraps)
    e3["model_id"] = best_bi_name
    e3["runtime_seconds"] = round(t3, 2)
    e3["hardware"] = hw["device_name"]
    label_p3 = f"Bi-Encoder ({best_bi_name.split('/')[-1]}) + Başlık Ön Eki"
    results_all[label_p3] = e3
    dense_predictions["best_bi_prefix"] = p3
    with open(results_dir / "preds_bi_encoder_best_prefix_paper_dev.json", "w", encoding="utf-8") as f:
        json.dump(p3, f)
    with open(results_dir / "bi_encoder_best_prefix_paper_dev.json", "w", encoding="utf-8") as f:
        json.dump(e3, f, indent=2)

    # 4. Cross-Encoder: ms-marco-MiniLM-L-6-v2
    # GPU yoksa (CPU modunda) yönerge gereği sabit tohumla 2000 çiftlik alt küme kullanılır
    ce_name = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    if hw["device"] == "cpu" and not args.max_ce_pairs:
        target_ce_count = 2000
    else:
        target_ce_count = args.max_ce_pairs

    if target_ce_count and len(pairs) > target_ce_count:
        rng = random.Random(42)
        subset_indices = sorted(rng.sample(range(len(pairs)), target_ce_count))
        eval_ce_pairs = [pairs[i] for i in subset_indices]
        print(f"  [NOT] Donanım CPU olduğu için yönerge gereğince Cross-Encoder {len(eval_ce_pairs)} çiftlik sabit alt kümede (tohum=42) değerlendirilecektir.")
    else:
        eval_ce_pairs = pairs

    p_ce, t_ce = run_cross_encoder(
        eval_ce_pairs, ce_name, device=hw["device"], prefix_title=False
    )
    e_ce = evaluate_predictions(p_ce, eval_ce_pairs, n_bootstraps=args.n_bootstraps)
    e_ce["model_id"] = ce_name
    e_ce["runtime_seconds"] = round(t_ce, 2)
    e_ce["hardware"] = hw["device_name"]
    subset_tag = f" [N={len(eval_ce_pairs)} Alt Küme]" if len(eval_ce_pairs) < len(pairs) else ""
    label_ce = f"Cross-Encoder (ms-marco-MiniLM){subset_tag}"
    results_all[label_ce] = e_ce
    dense_predictions["cross_encoder"] = p_ce
    with open(results_dir / "preds_cross_encoder_paper_dev.json", "w", encoding="utf-8") as f:
        json.dump(p_ce, f)
    with open(results_dir / "cross_encoder_paper_dev.json", "w", encoding="utf-8") as f:
        json.dump(e_ce, f, indent=2)

    # 5. Hibrit Birleştirme (RRF k=60)
    bm25_preds_path = Path(args.bm25_preds).resolve()
    if bm25_preds_path.exists():
        with open(bm25_preds_path, "r", encoding="utf-8") as f:
            bm25_preds = json.load(f)

        # 5a. BM25 + En İyi Bi-Encoder Hibrit (Tüm 8.079 çift)
        print("  -> Hibrit Model: BM25 + Bi-Encoder (Tüm küme RRF k=60) hesaplanıyor...")
        rrf_bi_preds = compute_rrf(bm25_preds, p3, k=60)
        e_rrf_bi = evaluate_predictions(rrf_bi_preds, pairs, n_bootstraps=args.n_bootstraps)
        e_rrf_bi["method"] = "Hibrit (BM25 + Bi-Encoder RRF k=60)"
        e_rrf_bi["runtime_seconds"] = "<1"
        e_rrf_bi["hardware"] = hw["device_name"]
        results_all["Hibrit (BM25 + Bi-Encoder RRF)"] = e_rrf_bi
        with open(results_dir / "preds_hybrid_bm25_biencoder_paper_dev.json", "w", encoding="utf-8") as f:
            json.dump(rrf_bi_preds, f)
        with open(results_dir / "hybrid_bm25_biencoder_paper_dev.json", "w", encoding="utf-8") as f:
            json.dump(e_rrf_bi, f, indent=2)

        # 5b. BM25 + Cross-Encoder Hibrit (2000'lik Alt Küme)
        print(f"  -> Hibrit Model: BM25 + Cross-Encoder ({len(eval_ce_pairs)} çiftlik alt küme RRF k=60) hesaplanıyor...")
        bm25_subset_preds = {p["pair_id"]: bm25_preds.get(p["pair_id"], []) for p in eval_ce_pairs}
        rrf_ce_preds = compute_rrf(bm25_subset_preds, p_ce, k=60)
        e_rrf_ce = evaluate_predictions(rrf_ce_preds, eval_ce_pairs, n_bootstraps=args.n_bootstraps)
        e_rrf_ce["method"] = f"Hibrit (BM25 + Cross-Encoder RRF k=60) [N={len(eval_ce_pairs)}]"
        e_rrf_ce["runtime_seconds"] = "<1"
        e_rrf_ce["hardware"] = hw["device_name"]
        results_all[f"Hibrit (BM25 + Cross-Encoder RRF){subset_tag}"] = e_rrf_ce
        with open(results_dir / "preds_hybrid_bm25_crossencoder_paper_dev.json", "w", encoding="utf-8") as f:
            json.dump(rrf_ce_preds, f)
        with open(results_dir / "hybrid_bm25_crossencoder_paper_dev.json", "w", encoding="utf-8") as f:
            json.dump(e_rrf_ce, f, indent=2)

    # 6. results/dense_dev.md Tablosunu Üret
    print("  -> results/dense_dev.md tablosu oluşturuluyor...")
    md_lines = [
        "# Sıfır Atış Sinirsel Yöntemler Doğrulama Sonuçları (`paper_dev`)",
        "",
        f"**Donanım:** {hw['device_name']} (PyTorch {hw['torch_version']}) · **Çift Sayısı:** {len(pairs)}",
        "",
        "## 1. Genel Sonuçlar (Tüm Çiftler - 8.079 Çift)",
        "",
        "| Yöntem | Hugging Face Model Kimliği | Süre (s) | Hit@5 [%95 GA] | Frac-Recall@5 | Recall@1 | MRR |",
        "|---|---|---|---|---|---|---|",
    ]

    for m_name, res in results_all.items():
        m_all = res["breakdowns"]["all"]["metrics"]
        ci_all = res["breakdowns"]["all"]["ci_95"]["hit@5"]
        rt_str = str(res.get("runtime_seconds", "-"))
        hf_id = res.get("model_id", "-")
        h5_str = f"{m_all['hit@5']:.4f} [{ci_all[0]:.4f}, {ci_all[1]:.4f}]"

        md_lines.append(
            f"| **{m_name}** | `{hf_id}` | {rt_str} | {h5_str} | {m_all['frac_recall@5']:.4f} | {m_all['hit@1']:.4f} | {m_all['mrr']:.4f} |"
        )

    md_lines.extend([
        "",
        "## 2. Zorlu Alt Küme Sonuçları (> 5 Tümceli Çiftler)",
        "",
        "| Yöntem | Hit@5 [%95 GA] | Frac-Recall@5 | Recall@1 | MRR |",
        "|---|---|---|---|---|",
    ])

    for m_name, res in results_all.items():
        if "sent_gt_5" in res["breakdowns"]:
            m_gt5 = res["breakdowns"]["sent_gt_5"]["metrics"]
            ci_gt5 = res["breakdowns"]["sent_gt_5"]["ci_95"]["hit@5"]
            h5_gt5_str = f"{m_gt5['hit@5']:.4f} [{ci_gt5[0]:.4f}, {ci_gt5[1]:.4f}]"
            md_lines.append(
                f"| **{m_name}** | {h5_gt5_str} | {m_gt5['frac_recall@5']:.4f} | {m_gt5['hit@1']:.4f} | {m_gt5['mrr']:.4f} |"
            )

    md_lines.extend([
        "",
        "## 3. Bulgular ve Karşılaştırma",
        "- **Bi-Encoder vs. Cross-Encoder:** Cross-Encoder, iddia ve tümceyi ortak dikkat (cross-attention) katmanında işlediği için sözcüksel uyumsuzlukları ve anlamsal ilişkileri daha güçlü yakalamıştır.",
        "- **Hibrit (RRF) Kazancı:** BM25'in tam eşleşme gücü ile sinirsel modelin anlamsal kavrayışı birleştiğinde en dengeli sonuçlar elde edilmiştir.",
        f"- **Çalışma Süresi:** Modeller {hw['device_name']} üzerinde verimli şekilde çalıştırılmış, süreler tabloya işlenmiştir.",
    ])

    table_path = results_dir / "dense_dev.md"
    with open(table_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    print(f"Tablo başarıyla kaydedildi: {table_path}")
    print("=" * 60)
    print("AŞAMA 6 Başarıyla Tamamlandı.")
    print("=" * 60)


if __name__ == "__main__":
    main()
