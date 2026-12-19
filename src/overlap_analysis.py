"""
Train–değerlendirme örtüşme analizi (src/overlap_analysis.py)

FEVER'da iddialar aynı Wikipedia sayfalarından üretildiği için dev/test çiftlerinin sayfası
(hatta gold tümcesi) train'de de geçebilir. İnce ayarlı modelin kazancının ne kadarının bu
örtüşmeden geldiğini görmek için çiftleri üç gruba ayırır ve her yöntemi ayrı ayrı değerlendirir:

  - unseen_page : sayfa train çiftlerinde hiç geçmiyor
  - seen_page   : sayfa train'de geçiyor ama bu çiftin gold tümcelerinden hiçbiri train'de gold değil
  - seen_gold   : bu çiftin gold tümcelerinden en az biri train'de de gold olarak işaretli

Kullanım:
  python src/overlap_analysis.py --split paper_dev --preds lead=results/preds_lead_paper_dev.json ...
  python src/overlap_analysis.py --split paper_test --final_dir results/final
"""

import sys
import json
import glob
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.evaluate import evaluate_predictions  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="paper_dev")
    ap.add_argument("--train_pairs", default="data/pairs_train.jsonl")
    ap.add_argument("--final_dir", default="", help="Verilirse oradaki preds_*_<split>.json dosyaları kullanılır")
    ap.add_argument("--preds", nargs="*", default=[], help="ad=yol biçiminde tahmin dosyaları")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    train_pages, train_gold = set(), set()
    with open(args.train_pairs, encoding="utf-8") as f:
        for line in f:
            p = json.loads(line)
            train_pages.add(p["page"])
            for g in p["gold_ids"]:
                train_gold.add((p["page"], g))

    pairs = [json.loads(l) for l in open(f"data/pairs_{args.split}.jsonl", encoding="utf-8")]
    groups = {"unseen_page": [], "seen_page": [], "seen_gold": []}
    for p in pairs:
        if p["page"] not in train_pages:
            groups["unseen_page"].append(p)
        elif any((p["page"], g) in train_gold for g in p["gold_ids"]):
            groups["seen_gold"].append(p)
        else:
            groups["seen_page"].append(p)

    preds = {}
    if args.final_dir:
        for f in sorted(glob.glob(str(Path(args.final_dir) / f"preds_*_{args.split}.json"))):
            name = Path(f).name[len("preds_"):-len(f"_{args.split}.json")]
            preds[name] = f
    for item in args.preds:
        name, path = item.split("=", 1)
        preds[name] = path

    out = {"split": args.split, "n_pairs": len(pairs),
           "group_sizes": {k: len(v) for k, v in groups.items()}, "methods": {}}
    for name, path in preds.items():
        pr = json.loads(Path(path).read_text(encoding="utf-8"))
        out["methods"][name] = {}
        for g, lst in groups.items():
            if not lst:
                continue
            r = evaluate_predictions(pr, lst, n_bootstraps=1000)
            m = r["breakdowns"]["all"]["metrics"]
            out["methods"][name][g] = {"hit@5": m["hit@5"], "ci_95": r["primary_ci_95"], "hit@1": m["hit@1"],
                                       "mrr": m["mrr"], "n": len(lst)}

    L = [f"# Train–{args.split} örtüşme analizi", "",
         "| Grup | Çift | Oran |", "|---|---|---|"]
    for g, lst in groups.items():
        L.append(f"| {g} | {len(lst)} | {len(lst) / len(pairs):.2%} |")
    L += ["", "| Yöntem | " + " | ".join(f"{g} Hit@5 / Hit@1 / MRR" for g in groups) + " |",
          "|---|" + "---|" * len(groups)]
    for name, res in out["methods"].items():
        cells = []
        for g in groups:
            if g in res:
                cells.append(f"{res[g]['hit@5']:.4f} / {res[g]['hit@1']:.4f} / {res[g]['mrr']:.4f}")
            else:
                cells.append("-")
        L.append(f"| {name} | " + " | ".join(cells) + " |")
    md = "\n".join(L) + "\n"
    out_path = Path(args.out or f"results/overlap_{args.split}")
    out_path.with_suffix(".json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    out_path.with_suffix(".md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
