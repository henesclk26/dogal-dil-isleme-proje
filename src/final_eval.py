"""
FEVER Nihai Değerlendirme (src/final_eval.py) — Aşama 8

DONDURULMUŞ yöntem listesini (results/frozen_methods.json) verilen bölümde çalıştırır.
Bu betik HİÇBİR seçim yapmaz: tüm ayarlar (BM25 k1/b, TF-IDF varyantı, bi-encoder modeli,
ince ayarlı model klasörü, RRF k) paper_dev üzerinde önceden seçilip dosyaya yazılmıştır (R4).

Kullanım:
  python src/final_eval.py --split paper_dev     # tutarlılık kontrolü (dev'de yeniden üretim)
  python src/final_eval.py --split paper_test    # NİHAİ test — yalnızca bir kez

paper_test için bir "çalıştırıldı" işareti (results/final/paper_test.DONE) yazılır; işaret varken
betik --force olmadan tekrar çalışmaz. Her çalıştırma logs/test_erisim_kaydi.md dosyasına eklenir.
"""

import sys
import json
import time
import random
import argparse
import statistics
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.evaluate import evaluate_predictions, compute_pair_metrics, paired_bootstrap_test  # noqa: E402
from src.baselines import rank_random, rank_lead, rank_tfidf, rank_bm25  # noqa: E402


def load_pairs(path: Path) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def check_predictions(preds: Dict[str, List[int]], pairs: List[Dict[str, Any]], name: str) -> None:
    for p in pairs:
        got = preds.get(p["pair_id"])
        assert got is not None, f"[{name}] tahmin eksik: {p['pair_id']}"
        assert sorted(got) == sorted(s["id"] for s in p["sentences"]), f"[{name}] eksik/fazla tümce: {p['pair_id']}"


def main():
    ap = argparse.ArgumentParser(description="Dondurulmuş yöntemlerle nihai değerlendirme")
    ap.add_argument("--split", default="paper_dev", choices=["paper_dev", "paper_test"])
    ap.add_argument("--frozen", default="results/frozen_methods.json")
    ap.add_argument("--out_dir", default="results/final")
    ap.add_argument("--n_bootstraps", type=int, default=1000)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    done_flag = out_dir / f"{args.split}.DONE"
    if args.split == "paper_test" and done_flag.exists() and not args.force:
        sys.exit("paper_test daha önce çalıştırıldı (R4). Bilinçli tekrar için --force kullanın ve günlüğe yazın.")

    frozen = json.loads(Path(args.frozen).read_text(encoding="utf-8"))
    pairs = load_pairs(Path(f"data/pairs_{args.split}.jsonl"))
    print(f"{args.split}: {len(pairs)} çift | dondurulmuş liste: {args.frozen}")

    preds_all: Dict[str, Dict[str, List[int]]] = {}
    results: Dict[str, Dict[str, Any]] = {}
    runtimes: Dict[str, float] = {}

    def record(key: str, preds: Dict[str, List[int]], t: float):
        check_predictions(preds, pairs, key)
        preds_all[key] = preds
        runtimes[key] = round(t, 1)
        res = evaluate_predictions(preds, pairs, n_bootstraps=args.n_bootstraps)
        res["method_key"] = key
        res["runtime_seconds"] = round(t, 1)
        results[key] = res
        with open(out_dir / f"preds_{key}_{args.split}.json", "w", encoding="utf-8") as f:
            json.dump(preds, f)
        m = res["breakdowns"]["all"]["metrics"]
        print(f"  {key:28s} Hit@5 {m['hit@5']:.4f} R@1 {m['hit@1']:.4f} MRR {m['mrr']:.4f} ({t:.1f} s)", flush=True)

    # --- Random (5 tohum; ana tabloda tohum ortalaması, tahmin dosyası ilk tohum) ---
    t0 = time.time()
    seed_scores = []
    first = None
    for seed in frozen["random"]["seeds"]:
        rng = random.Random(seed)
        pr = {p["pair_id"]: rank_random(p["sentences"], rng) for p in pairs}
        first = first or pr
        seed_scores.append(evaluate_predictions(pr, pairs, n_bootstraps=10)["breakdowns"])
    record("random", first, time.time() - t0)
    results["random"]["seed_mean"] = {
        cat: {met: round(statistics.mean(s[cat]["metrics"][met] for s in seed_scores), 4)
              for met in seed_scores[0][cat]["metrics"]}
        for cat in ["all", "sent_gt_5"]
    }
    results["random"]["seed_std_hit@5"] = round(statistics.stdev(s["all"]["metrics"]["hit@5"] for s in seed_scores), 4)

    # --- Lead ---
    t0 = time.time()
    record("lead", {p["pair_id"]: rank_lead(p["sentences"]) for p in pairs}, time.time() - t0)

    # --- TF-IDF ---
    cfg = frozen["tfidf"]
    t0 = time.time()
    record("tfidf", {p["pair_id"]: rank_tfidf(p["claim"], p["sentences"], ngram_range=tuple(cfg["ngram_range"]),
                                               sublinear_tf=cfg["sublinear_tf"]) for p in pairs}, time.time() - t0)

    # --- BM25 ---
    cfg = frozen["bm25"]
    t0 = time.time()
    record("bm25", {p["pair_id"]: rank_bm25(p["claim"], p["sentences"], k1=cfg["k1"], b=cfg["b"]) for p in pairs},
           time.time() - t0)

    # --- Sinirsel yöntemler (ağır içe aktarımlar burada) ---
    import torch
    from src.dense import run_bi_encoder, run_cross_encoder, compute_rrf
    from src.train_ce import score_pairs
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    device = "cuda" if torch.cuda.is_available() else "cpu"
    hw = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"

    cfg = frozen["bi_encoder"]
    pr, t = run_bi_encoder(pairs, cfg["model"], device=device, prefix_title=cfg["prefix_title"])
    record("bi_encoder", pr, t)

    cfg = frozen["cross_encoder_zeroshot"]
    pr, t = run_cross_encoder(pairs, cfg["model"], device=device, prefix_title=cfg["prefix_title"])
    record("ce_zeroshot", pr, t)

    cfg = frozen["cross_encoder_finetuned"]
    tok = AutoTokenizer.from_pretrained(cfg["model_dir"])
    mdl = AutoModelForSequenceClassification.from_pretrained(cfg["model_dir"]).to(device)
    t0 = time.time()
    pr, _ = score_pairs(mdl, tok, pairs, cfg["prefix_title"], device)
    record("ce_finetuned", pr, time.time() - t0)
    del mdl
    torch.cuda.empty_cache()

    k = frozen["rrf_k"]
    for name, (a, b) in frozen["hybrids"].items():
        t0 = time.time()
        record(name, compute_rrf(preds_all[a], preds_all[b], k=k), time.time() - t0)

    # --- Eşleştirilmiş bootstrap karşılaştırmaları (Hit@5, MRR) ---
    def per_pair(key, metric):
        return [compute_pair_metrics(preds_all[key][p["pair_id"]], p["gold_ids"])[metric] for p in pairs]

    comparisons = []
    for a, b in frozen["comparisons"]:
        for metric in ["hit@5", "mrr"]:
            diff, pval = paired_bootstrap_test(per_pair(a, metric), per_pair(b, metric),
                                               n_bootstraps=args.n_bootstraps)
            comparisons.append({"a": a, "b": b, "metric": metric, "diff_a_minus_b": round(diff, 4),
                                "p_value": round(pval, 4)})

    summary = {
        "split": args.split, "n_pairs": len(pairs), "hardware": hw, "torch_version": torch.__version__,
        "frozen_config": frozen, "timestamp": datetime.now().isoformat(timespec="seconds"),
        "results": results, "comparisons": comparisons,
    }
    with open(out_dir / f"summary_{args.split}.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    if args.split == "paper_test":
        done_flag.write_text(summary["timestamp"], encoding="utf-8")
    log = Path("logs/test_erisim_kaydi.md")
    if not log.exists():
        log.write_text("# Değerlendirme Erişim Kaydı (R4)\n\n| Zaman | Bölüm | Not |\n|---|---|---|\n", encoding="utf-8")
    with open(log, "a", encoding="utf-8") as f:
        f.write(f"| {summary['timestamp']} | {args.split} | final_eval.py{' --force' if args.force else ''} |\n")
    print(f"Özet: {out_dir / f'summary_{args.split}.json'}")


if __name__ == "__main__":
    main()
