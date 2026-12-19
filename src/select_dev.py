"""
İnce ayar koşularının paper_dev özeti ve yöntem seçimi (src/select_dev.py) — Aşama 7 sonu

- results/ft_*_paper_dev.json dosyalarını toplar (öğrenme eğrisi + ablasyonlar).
- Adayları eşleştirilmiş bootstrap ile karşılaştırır (Hit@5 ve MRR).
- BM25 + ince ayarlı CE hibritini (RRF) dev üzerinde dener.
- Seçim kuralı: en yüksek dev MRR'ı veren koşu seçilir. Not: Bu kural koşuların çoğunun dev skorları
  görüldükten sonra yazılmıştır (önceden kayıtlı değildir); ancak paper_test'ten ÖNCE sabitlenmiştir.
  Birincil ölçüt Hit@5'te en iyi adaylar istatistiksel olarak ayırt edilemediği için ayırıcı ölçüt MRR'dır.
- Çıktı: results/finetune_dev.md
"""

import sys
import json
import glob
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.evaluate import evaluate_predictions, compute_pair_metrics, paired_bootstrap_test  # noqa: E402
from src.dense import compute_rrf  # noqa: E402


def main():
    pairs = [json.loads(l) for l in open("data/pairs_paper_dev.jsonl", encoding="utf-8")]
    runs = {}
    for f in sorted(glob.glob("results/ft_*_paper_dev.json")):
        r = json.loads(Path(f).read_text(encoding="utf-8"))
        name = Path(f).name[len("ft_"):-len("_paper_dev.json")]
        runs[name] = r
    preds = {n: json.loads(Path(f"results/preds_ft_{n}_paper_dev.json").read_text(encoding="utf-8")) for n in runs}
    base = {
        "bm25": json.loads(Path("results/preds_bm25_best_paper_dev.json").read_text(encoding="utf-8")),
        "ce_zeroshot": json.loads(Path("results/preds_cross_encoder_paper_dev.json").read_text(encoding="utf-8")),
    }

    def per_pair(pr, metric):
        return [compute_pair_metrics(pr[p["pair_id"]], p["gold_ids"])[metric] for p in pairs]

    L = ["# İnce Ayarlı Cross-Encoder — `paper_dev` Sonuçları ve Seçim", "",
         "Başlangıç modeli: `cross-encoder/ms-marco-MiniLM-L-6-v2`. Ortak ayarlar: 1 epoch, lr 2e-5, batch 32, "
         "max_len 256, warmup %10, pozitif başına 4 sayfa içi negatif, tohum 42, bf16. "
         "Doğrulama: train iddialarının %5'inden 3.000 çift (iddia düzeyinde ayrık).", "",
         "| Koşu | Eğitim iddiası | Örnek | Başlık ön eki | Eğitim (s) | Hit@5 [%95 GA] | Hit@1 | MRR | >5 tümce Hit@5 |",
         "|---|---|---|---|---|---|---|---|---|"]
    order = sorted(runs, key=lambda n: (runs[n]["train_meta"]["prefix_title"], runs[n]["train_meta"]["n_claims"] or 10**9))
    for n in order:
        r, tm = runs[n], runs[n]["train_meta"]
        m, ci = r["breakdowns"]["all"]["metrics"], r["primary_ci_95"]
        L.append(f"| {n} | {tm['n_claims'] or 'tümü (' + str(tm['train_pairs']) + ' çift)'} | {tm['examples']} | "
                 f"{'evet' if tm['prefix_title'] else 'hayır'} | {tm['train_seconds']} | {m['hit@5']:.4f} [{ci[0]:.4f}, {ci[1]:.4f}] | "
                 f"{m['hit@1']:.4f} | {m['mrr']:.4f} | {r['breakdowns']['sent_gt_5']['metrics']['hit@5']:.4f} |")

    best = max(runs, key=lambda n: runs[n]["breakdowns"]["all"]["metrics"]["mrr"])
    hybrid = compute_rrf(base["bm25"], preds[best], k=60)
    hres = evaluate_predictions(hybrid, pairs)
    hm = hres["breakdowns"]["all"]["metrics"]
    L += ["", f"Hibrit BM25 + `{best}` (RRF k=60): Hit@5 {hm['hit@5']:.4f} {hres['primary_ci_95']}, "
              f"Hit@1 {hm['hit@1']:.4f}, MRR {hm['mrr']:.4f}."]

    L += ["", "## Eşleştirilmiş bootstrap karşılaştırmaları (paper_dev, 1000 örneklem)", "",
          "| A | B | Ölçüt | A − B | p |", "|---|---|---|---|---|"]
    comps = [(best, "bm25"), (best, "ce_zeroshot")]
    comps += [(best, n) for n in order if n != best]
    allp = {**preds, **base, "hybrid_bm25_" + best: hybrid}
    comps.append(("hybrid_bm25_" + best, best))
    for a, b in comps:
        for met in ["hit@5", "mrr"]:
            d, pv = paired_bootstrap_test(per_pair(allp[a], met), per_pair(allp[b], met))
            L.append(f"| {a} | {b} | {met} | {d:+.4f} | {pv} |")
    L += ["", f"**Seçim (en yüksek dev MRR):** `{best}`. Nihai test için dondurulan model budur. "
              "Not: Birincil ölçüt Hit@5'te en iyi koşular birbirinden anlamlı biçimde ayrılmadığı için seçim dev MRR'ına "
              "göre yapılmıştır. Bu kural koşu sonuçlarının çoğu görüldükten sonra belirlenmiş, paper_test'ten önce sabitlenmiştir."]
    Path("results/finetune_dev.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
