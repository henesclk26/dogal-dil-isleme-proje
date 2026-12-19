"""
Hata analizi (src/error_analysis.py) — Aşama 9

1. Seçilen yöntemin Hit@5 = 0 olduğu çiftlerden sabit tohumla N örnek çeker ve CSV'ye yazar.
   - 'oneri_kategori' sütunu BASİT SEZGİSEL kurallarla otomatik doldurulur (yalnızca öneri).
   - 'kategori' sütunu BOŞTUR: nihai kategori insan tarafından atanır (rapora böyle yazılır).
2. BM25'in bulup modelin kaçırdığı ve tersi örneklerden 10'ar tane çıkarır.
3. Hataların nesnel özelliklerini (sayfa uzunluğu, etiket, çok sayfalı kanıt, gold sırası) tüm
   küme oranlarıyla karşılaştırarak results/error_analysis_<split>.md dosyasına yazar.

Kullanım:
  python src/error_analysis.py --split paper_test --method ce_finetuned --compare bm25
"""

import sys
import csv
import json
import random
import argparse
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.evaluate import compute_pair_metrics  # noqa: E402
from src.baselines import tokenize  # noqa: E402
from src.prepare import normalize_text  # noqa: E402

PRONOUNS = {"he", "she", "it", "they", "his", "her", "its", "their", "him", "them"}
STOP = {"the", "a", "an", "of", "in", "is", "was", "and", "to", "for", "on", "by", "as", "at", "with", "from", "be"}


def content_tokens(text):
    return {t for t in tokenize(text) if t not in STOP}


def suggest(pair, gold_texts, top1_text):
    """Sezgisel kategori önerisi (insan etiketlemesinin yerine GEÇMEZ)."""
    out = []
    first_words = [tokenize(t)[:1] for t in gold_texts]
    if any(w and w[0] in PRONOUNS for w in first_words):
        out.append("1-eş-gönderim/zamir")
    c = content_tokens(pair["claim"])
    g = set().union(*[content_tokens(t) for t in gold_texts]) if gold_texts else set()
    overlap = len(c & g) / max(1, len(c))
    if overlap < 0.25:
        out.append("2-parafraz/sözcük uyumsuzluğu")
    if any(ch.isdigit() for ch in pair["claim"]):
        out.append("3-sayı/tarih")
    if pair["label"] == "REFUTES":
        out.append("4-olumsuzlama/çelişki")
    if pair.get("multi_page"):
        out.append("5-çok adımlı/başka sayfa")
    t1 = len(c & content_tokens(top1_text)) / max(1, len(c))
    if t1 >= 0.6 and t1 > overlap:
        out.append("6-eksik gold notu?")
    return "; ".join(out) if out else "7-diğer"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="paper_test")
    ap.add_argument("--method", default="ce_finetuned")
    ap.add_argument("--compare", default="bm25")
    ap.add_argument("--final_dir", default="results/final")
    ap.add_argument("--n", type=int, default=80)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    fd = Path(args.final_dir)
    pairs = [json.loads(l) for l in open(f"data/pairs_{args.split}.jsonl", encoding="utf-8")]
    pm = json.loads((fd / f"preds_{args.method}_{args.split}.json").read_text(encoding="utf-8"))
    pc = json.loads((fd / f"preds_{args.compare}_{args.split}.json").read_text(encoding="utf-8"))

    def hit5(preds, p):
        return compute_pair_metrics(preds[p["pair_id"]], p["gold_ids"], ks=[5])["hit@5"]

    fails = [p for p in pairs if hit5(pm, p) == 0]
    rng = random.Random(args.seed)
    sample = rng.sample(fails, min(args.n, len(fails)))

    def row(p, preds):
        sents = {s["id"]: normalize_text(s["text"]) for s in p["sentences"]}
        ranked = preds[p["pair_id"]]
        gold_ranks = [ranked.index(g) + 1 for g in p["gold_ids"] if g in ranked]
        gold_texts = [sents[g] for g in p["gold_ids"] if g in sents]
        top = [sents[s] for s in ranked[:3]]
        return {
            "pair_id": p["pair_id"], "label": p["label"], "page": normalize_text(p["page"]),
            "n_sentences": len(p["sentences"]), "multi_page": p.get("multi_page", False),
            "claim": p["claim"], "gold_ids": " ".join(map(str, p["gold_ids"])),
            "gold_best_rank": min(gold_ranks) if gold_ranks else "",
            "gold_text": " || ".join(gold_texts),
            "pred1": top[0] if top else "", "pred2": top[1] if len(top) > 1 else "",
            "pred3": top[2] if len(top) > 2 else "",
            "oneri_kategori": suggest(p, gold_texts, top[0] if top else ""),
            "kategori": "",
        }

    rows = [row(p, pm) for p in sample]
    out_csv = Path("results") / f"error_analysis_{args.split}.csv"
    with open(out_csv, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    a_wins = [p for p in pairs if hit5(pc, p) == 1 and hit5(pm, p) == 0]
    b_wins = [p for p in pairs if hit5(pm, p) == 1 and hit5(pc, p) == 0]
    contrast = []
    for tag, lst, preds in [(f"{args.compare}_buldu_{args.method}_kacirdi", a_wins, pm),
                            (f"{args.method}_buldu_{args.compare}_kacirdi", b_wins, pc)]:
        for p in rng.sample(lst, min(10, len(lst))):
            r = row(p, preds)
            r["durum"] = tag
            contrast.append(r)
    if contrast:
        with open(Path("results") / f"error_contrast_{args.split}.csv", "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(contrast[0].keys()))
            w.writeheader()
            w.writerows(contrast)

    # ---- Nesnel özet ----
    def share(lst, fn):
        return sum(1 for p in lst if fn(p)) / max(1, len(lst))

    feats = [
        ("Sayfa >20 tümce", lambda p: len(p["sentences"]) > 20),
        ("Sayfa ≤5 tümce", lambda p: len(p["sentences"]) <= 5),
        ("Etiket REFUTES", lambda p: p["label"] == "REFUTES"),
        ("Çok sayfalı kanıt", lambda p: p.get("multi_page", False)),
        ("İddiada rakam var", lambda p: any(ch.isdigit() for ch in p["claim"])),
    ]
    sugg = Counter(s for r in rows for s in r["oneri_kategori"].split("; "))
    ranks = [r["gold_best_rank"] for r in rows if r["gold_best_rank"] != ""]
    L = [f"# Hata Analizi (`{args.split}`, yöntem: `{args.method}`)", "",
         f"- Hit@5 = 0 olan çift sayısı: **{len(fails)} / {len(pairs)}** ({len(fails) / len(pairs):.2%})",
         f"- İncelenen örnek: {len(rows)} (tohum {args.seed}) → `{out_csv.as_posix()}`",
         f"- `{args.compare}` bulup `{args.method}` kaçırdı: {len(a_wins)} çift; tersi: {len(b_wins)} çift "
         f"→ `results/error_contrast_{args.split}.csv`", "",
         "## Hataların nesnel özellikleri (tüm hatalar, tüm küme ile karşılaştırma)", "",
         "| Özellik | Hatalarda oran | Tüm kümede oran |", "|---|---|---|"]
    for name, fn in feats:
        L.append(f"| {name} | {share(fails, fn):.2%} | {share(pairs, fn):.2%} |")
    if ranks:
        ranks_sorted = sorted(ranks)
        L += ["", f"İncelenen örneklerde gold tümcenin en iyi sırası: medyan {ranks_sorted[len(ranks) // 2]}, "
                  f"en küçük {ranks_sorted[0]}, en büyük {ranks_sorted[-1]}."]
    L += ["", "## Sezgisel kategori ÖNERİLERİ (otomatik, insan etiketi değildir)", "",
          "Bir örnek birden çok öneri alabilir. Nihai kategoriler CSV'deki `kategori` sütununa elle girilmelidir.", "",
          "| Öneri | Örnek sayısı |", "|---|---|"]
    for k, v in sugg.most_common():
        L.append(f"| {k} | {v} |")
    L += ["", "## İnsan etiketlemesi", "", "[DOLDURULACAK: CSV'deki `kategori` sütunu doldurulduktan sonra "
          "kategori sıklık tablosu ve her kategoriden 1–2 örnek buraya yazılacak.]", "",
          "## Örnekler (ilk 6 örnek, otomatik seçim)", ""]
    for r in rows[:6]:
        L += [f"**{r['pair_id']}** ({r['label']}, {r['n_sentences']} tümce, gold en iyi sıra: {r['gold_best_rank']})",
              f"- İddia: {r['claim']}", f"- Gold: {r['gold_text']}", f"- Model 1. tahmin: {r['pred1']}",
              f"- Öneri: {r['oneri_kategori']}", ""]
    (Path("results") / f"error_analysis_{args.split}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[:20]))


if __name__ == "__main__":
    main()
