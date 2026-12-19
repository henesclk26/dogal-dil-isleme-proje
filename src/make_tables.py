"""
Sonuç tabloları ve grafikleri (src/make_tables.py) — Aşama 8

Tüm sayılar results/final/summary_<split>.json ve tahmin dosyalarından OTOMATİK üretilir;
elle sayı yazılmaz (R1).

Kullanım:
  python src/make_tables.py --split paper_test
Çıktılar:
  results/final_table_<split>.md
  docs/fig_recall_at_k_<split>.png, docs/fig_hit5_bucket_<split>.png, docs/fig_hit5_label_<split>.png
  docs/fig_learning_curve.png (paper_dev üzerindeki ince ayar koşularından)
"""

import sys
import json
import glob
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.evaluate import compute_pair_metrics  # noqa: E402

LABELS = {
    "random": "Rastgele",
    "lead": "Lead (sayfa sırası)",
    "tfidf": "TF-IDF (1-2 gram, sublinear)",
    "bm25": "BM25 (k1=0.9, b=0.5)",
    "bi_encoder": "Bi-encoder (MiniLM + başlık)",
    "ce_zeroshot": "Cross-encoder (sıfır atış)",
    "ce_finetuned": "Cross-encoder (ince ayarlı)",
    "hybrid_bm25_bi": "Hibrit BM25 + bi-encoder (RRF)",
    "hybrid_bm25_ce_zs": "Hibrit BM25 + CE sıfır atış (RRF)",
    "hybrid_bm25_ce_ft": "Hibrit BM25 + CE ince ayarlı (RRF)",
}
# Doğrulanmış kategorik palet (dataviz referans paleti, açık tema, sabit sıra)
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
MARKERS = ["o", "s", "^", "D", "v"]
INK, MUTED, GRID = "#1f1f1e", "#6b6a63", "#e4e3de"


def style_axes(ax):
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def fmt(x):
    return f"{x:.4f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="paper_test")
    ap.add_argument("--final_dir", default="results/final")
    ap.add_argument("--docs_dir", default="docs")
    args = ap.parse_args()

    fd, dd = Path(args.final_dir), Path(args.docs_dir)
    dd.mkdir(parents=True, exist_ok=True)
    summ = json.loads((fd / f"summary_{args.split}.json").read_text(encoding="utf-8"))
    res = summ["results"]
    keys = list(res.keys())
    pairs = [json.loads(l) for l in open(f"data/pairs_{args.split}.jsonl", encoding="utf-8")]

    # ---------- Tablo ----------
    L = [f"# Nihai Sonuçlar (`{args.split}`, {summ['n_pairs']} çift)", "",
         f"Donanım: {summ['hardware']} · PyTorch {summ['torch_version']} · Zaman: {summ['timestamp']}",
         "Bu tablo `src/make_tables.py` tarafından `results/final/summary_" + args.split + ".json` dosyasından üretilmiştir.", "",
         "## 1. Tüm çiftler", "",
         "| Yöntem | Hit@5 [%95 GA] | Frac-Recall@5 | Hit@1 | Hit@3 | MRR | Süre (s) |",
         "|---|---|---|---|---|---|---|"]
    for k in keys:
        m = res[k]["breakdowns"]["all"]["metrics"]
        ci = res[k]["breakdowns"]["all"]["ci_95"]["hit@5"]
        L.append(f"| {LABELS.get(k, k)} | {fmt(m['hit@5'])} [{ci[0]:.4f}, {ci[1]:.4f}] | {fmt(m['frac_recall@5'])} | "
                 f"{fmt(m['hit@1'])} | {fmt(m['hit@3'])} | {fmt(m['mrr'])} | {res[k]['runtime_seconds']} |")
    if "seed_mean" in res.get("random", {}):
        sm = res["random"]["seed_mean"]["all"]
        L += ["", f"Rastgele satırı ilk tohumdur; 5 tohum ortalaması: Hit@5 {fmt(sm['hit@5'])} "
                  f"(std {res['random']['seed_std_hit@5']}), Hit@1 {fmt(sm['hit@1'])}, MRR {fmt(sm['mrr'])}."]

    n_gt5 = res[keys[0]]["breakdowns"]["sent_gt_5"]["count"]
    L += ["", f"## 2. Yalnızca >5 tümceli sayfalar ({n_gt5} çift)", "",
          "| Yöntem | Hit@5 [%95 GA] | Frac-Recall@5 | Hit@1 | MRR |", "|---|---|---|---|---|"]
    for k in keys:
        b = res[k]["breakdowns"]["sent_gt_5"]
        m, ci = b["metrics"], b["ci_95"]["hit@5"]
        L.append(f"| {LABELS.get(k, k)} | {fmt(m['hit@5'])} [{ci[0]:.4f}, {ci[1]:.4f}] | {fmt(m['frac_recall@5'])} | "
                 f"{fmt(m['hit@1'])} | {fmt(m['mrr'])} |")

    cats = [("bucket_le_5", "≤5"), ("bucket_6_20", "6–20"), ("bucket_21_50", "21–50"), ("bucket_gt_50", ">50"),
            ("label_supports", "SUPPORTS"), ("label_refutes", "REFUTES"),
            ("multi_page_false", "tek sayfa"), ("multi_page_true", "çok sayfa")]
    cats = [c for c in cats if c[0] in res[keys[0]]["breakdowns"]]
    L += ["", "## 3. Kırılımlar (Hit@5)", "",
          "| Yöntem | " + " | ".join(f"{n} (n={res[keys[0]]['breakdowns'][c]['count']})" for c, n in cats) + " |",
          "|---|" + "---|" * len(cats)]
    for k in keys:
        L.append(f"| {LABELS.get(k, k)} | " + " | ".join(fmt(res[k]["breakdowns"][c]["metrics"]["hit@5"]) for c, _ in cats) + " |")

    fail_counts = []
    for k in keys:
        pr = json.loads((fd / f"preds_{k}_{args.split}.json").read_text(encoding="utf-8"))
        n_fail = sum(1 for p in pairs if not set(pr[p["pair_id"]][:5]) & set(p["gold_ids"]))
        fail_counts.append(f"{LABELS.get(k, k)}: {n_fail}")
    L += ["", "Hit@5 = 0 olan çift sayısı: " + "; ".join(fail_counts) + "."]

    L += ["", "## 4. Eşleştirilmiş bootstrap karşılaştırmaları (1000 örneklem)", "",
          "| A | B | Ölçüt | A − B | p |", "|---|---|---|---|---|"]
    for c in summ["comparisons"]:
        L.append(f"| {LABELS.get(c['a'], c['a'])} | {LABELS.get(c['b'], c['b'])} | {c['metric']} | "
                 f"{c['diff_a_minus_b']:+.4f} | {c['p_value']} |")
    (Path("results") / f"final_table_{args.split}.md").write_text("\n".join(L) + "\n", encoding="utf-8")

    # ---------- Şekil 1: Hit@k eğrisi ----------
    show = [k for k in ["random", "lead", "bm25", "ce_zeroshot", "ce_finetuned"] if k in keys]
    ks = list(range(1, 11))
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=200)
    for i, key in enumerate(show):
        preds = json.loads((fd / f"preds_{key}_{args.split}.json").read_text(encoding="utf-8"))
        ys = []
        for k in ks:
            ys.append(sum(compute_pair_metrics(preds[p["pair_id"]], p["gold_ids"], ks=[k])[f"hit@{k}"]
                          for p in pairs) / len(pairs))
        ax.plot(ks, ys, color=COLORS[i], linewidth=2, marker=MARKERS[i], markersize=5, label=LABELS[key])
    ax.axvline(5, color=MUTED, linewidth=1, linestyle=":")
    ax.text(5.1, 0.22, "k = 5 (birincil ölçüt)", color=MUTED, fontsize=8)
    ax.set_xticks(ks)
    ax.set_xlabel("k (ilk k tümce)", color=INK, fontsize=9)
    ax.set_ylabel("Hit@k", color=INK, fontsize=9)
    ax.set_ylim(0.1, 1.02)
    style_axes(ax)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.set_title(f"İlk k içinde en az bir gold tümce bulunma oranı ({args.split})", color=INK, fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(dd / f"fig_recall_at_k_{args.split}.png")
    plt.close(fig)

    # ---------- Şekil 2 ve 3: kırılım çubukları ----------
    def grouped(cat_list, fname, title):
        sel = [k for k in ["lead", "bm25", "ce_finetuned"] if k in keys]
        fig, ax = plt.subplots(figsize=(7.2, 3.8), dpi=200)
        w = 0.8 / len(sel)
        for i, key in enumerate(sel):
            xs = [j + (i - (len(sel) - 1) / 2) * w for j in range(len(cat_list))]
            ys = [res[key]["breakdowns"][c]["metrics"]["hit@5"] for c, _ in cat_list]
            bars = ax.bar(xs, ys, width=w - 0.03, color=COLORS[[1, 2, 4][i]], label=LABELS[key],
                          edgecolor="white", linewidth=1)
            for x, y in zip(xs, ys):
                ax.text(x, y + 0.01, f"{y:.2f}", ha="center", fontsize=7, color=INK)
        ax.set_xticks(range(len(cat_list)))
        ax.set_xticklabels([f"{n}\n(n={res[sel[0]]['breakdowns'][c]['count']})" for c, n in cat_list], fontsize=8)
        ax.set_ylim(0, 1.08)
        ax.set_ylabel("Hit@5", color=INK, fontsize=9)
        style_axes(ax)
        ax.legend(frameon=False, fontsize=8, ncol=len(sel), loc="upper center", bbox_to_anchor=(0.5, -0.18))
        ax.set_title(title, color=INK, fontsize=10, loc="left")
        fig.tight_layout()
        fig.savefig(dd / fname)
        plt.close(fig)

    grouped([c for c in cats if c[0].startswith("bucket")],f"fig_hit5_bucket_{args.split}.png", f"Sayfa uzunluğuna (tümce sayısı) göre Hit@5 ({args.split})")
    grouped([c for c in cats if c[0].startswith(("label", "multi"))], f"fig_hit5_label_{args.split}.png",
            f"Etikete ve çok sayfalı kanıta göre Hit@5 ({args.split})")

    # ---------- Şekil 4: öğrenme eğrisi (paper_dev) ----------
    runs = []
    for f in glob.glob("results/ft_lc_*_paper_dev.json"):
        r = json.loads(Path(f).read_text(encoding="utf-8"))
        runs.append((r["train_meta"]["train_pairs"], r["breakdowns"]["all"]["metrics"]))
    if runs:
        runs.sort()
        fig, ax = plt.subplots(figsize=(7.2, 3.8), dpi=200)
        xs = [n for n, _ in runs]
        for i, (met, lab) in enumerate([("hit@5", "Hit@5"), ("mrr", "MRR"), ("hit@1", "Hit@1")]):
            ys = [m[met] for _, m in runs]
            ax.plot(xs, ys, color=COLORS[i], linewidth=2, marker=MARKERS[i], markersize=5, label=lab)
            ax.text(xs[-1], ys[-1] + 0.008, f"{ys[-1]:.3f}", fontsize=8, color=INK, ha="center")
        ax.set_xscale("log")
        ax.set_xticks(xs)
        ax.set_xticklabels([f"{x:,}".replace(",", ".") for x in xs], fontsize=8)
        ax.set_xlabel("Eğitimde kullanılan (iddia, sayfa) çifti sayısı (log ölçek; başlık ön eki yok)", color=INK, fontsize=9)
        ax.minorticks_off()
        ax.set_ylabel("Skor (paper_dev)", color=INK, fontsize=9)
        style_axes(ax)
        ax.legend(frameon=False, fontsize=8, loc="lower right")
        ax.set_title("İnce ayarlı cross-encoder: eğitim verisi miktarı → paper_dev başarımı", color=INK,
                     fontsize=10, loc="left")
        fig.tight_layout()
        fig.savefig(dd / "fig_learning_curve.png")
        plt.close(fig)
    print("Tablolar ve şekiller üretildi.")


if __name__ == "__main__":
    main()
