"""
FEVER Cross-Encoder İnce Ayarı (src/train_ce.py) — Aşama 7

Bu betik bir cross-encoder modelini (iddia, tümce) çiftleri üzerinde ikili sınıflandırma
(BCE kaybı) ile ince ayarlar ve sayfa içi tümce sıralaması için kullanır.

Eğitim verisi (yalnızca train bölümünden):
  - Pozitif  = çiftin gold kanıt tümceleri
  - Negatif  = AYNI sayfadaki gold olmayan tümceler (pozitif başına en fazla N tane, sabit tohumla)
  - Doğrulama = train iddialarının %5'i (İDDİA düzeyinde ayrılır; aynı iddianın çiftleri
    hem eğitimde hem doğrulamada yer almaz)

Kullanım örnekleri:
  # Eğitim + paper_dev değerlendirmesi
  python src/train_ce.py --run_name ce_minilm_20k --n_claims 20000

  # Yalnızca tahmin (eğitilmiş model ile, ör. paper_test için final_eval.py kullanır)
  python src/train_ce.py --predict_only --model_dir C:/fever_models/ce_minilm_20k \
      --eval_pairs data/pairs_paper_test.jsonl --eval_split paper_test

Model ağırlıkları varsayılan olarak OneDrive dışına (C:/fever_models) kaydedilir (R6).
"""

import sys
import json
import time
import random
import argparse
from pathlib import Path
from typing import Dict, List, Any, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.evaluate import evaluate_predictions  # noqa: E402
from src.prepare import normalize_text  # noqa: E402


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_pairs(path: Path) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def sentence_text(pair: Dict[str, Any], sent: Dict[str, Any], prefix_title: bool) -> str:
    """Tümce metnini (isteğe bağlı olarak 'Başlık : ' ön ekiyle) döndürür."""
    text = normalize_text(sent["text"])
    if prefix_title:
        title = normalize_text(pair["page"].replace("_", " "))
        return f"{title} : {text}"
    return text


def split_train_val(
    pairs: List[Dict[str, Any]], val_frac: float, n_claims: int, seed: int
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """İddia düzeyinde train/doğrulama ayrımı ve isteğe bağlı iddia alt kümesi."""
    claim_ids = sorted({p["claim_id"] for p in pairs})
    rng = random.Random(seed)
    rng.shuffle(claim_ids)
    n_val = int(len(claim_ids) * val_frac)
    val_ids = set(claim_ids[:n_val])
    train_pool = claim_ids[n_val:]
    if n_claims and n_claims < len(train_pool):
        train_pool = train_pool[:n_claims]
    train_ids = set(train_pool)
    train_pairs = [p for p in pairs if p["claim_id"] in train_ids]
    val_pairs = [p for p in pairs if p["claim_id"] in val_ids]
    return train_pairs, val_pairs


def build_examples(
    pairs: List[Dict[str, Any]], neg_per_pos: int, prefix_title: bool, seed: int
) -> List[Tuple[str, str, float]]:
    """Pozitif ve sayfa içi negatif örneklerden (iddia, tümce, etiket) listesi kurar."""
    rng = random.Random(seed)
    examples: List[Tuple[str, str, float]] = []
    for p in pairs:
        gold = set(p["gold_ids"])
        pos = [s for s in p["sentences"] if s["id"] in gold]
        neg = [s for s in p["sentences"] if s["id"] not in gold]
        for s in pos:
            examples.append((p["claim"], sentence_text(p, s, prefix_title), 1.0))
        n_neg = min(len(neg), neg_per_pos * max(1, len(pos)))
        for s in rng.sample(neg, n_neg):
            examples.append((p["claim"], sentence_text(p, s, prefix_title), 0.0))
    rng.shuffle(examples)
    return examples


@torch.no_grad()
def score_pairs(
    model, tokenizer, pairs: List[Dict[str, Any]], prefix_title: bool,
    device: str, batch_size: int = 256, max_len: int = 256,
) -> Tuple[Dict[str, List[int]], Dict[str, List[float]]]:
    """Her çiftin tümcelerini skorlar; sıralı kimlik listesi ve skorları döndürür."""
    model.eval()
    flat: List[Tuple[int, int, str, str]] = []  # (pair_idx, sent_id, claim, text)
    for i, p in enumerate(pairs):
        for s in p["sentences"]:
            flat.append((i, s["id"], p["claim"], sentence_text(p, s, prefix_title)))

    # Uzunluğa göre sırala (dinamik dolgu ile hızlı çıkarım)
    order = sorted(range(len(flat)), key=lambda j: len(flat[j][2]) + len(flat[j][3]))
    scores = np.zeros(len(flat), dtype=np.float32)
    for b in range(0, len(order), batch_size):
        idx = order[b:b + batch_size]
        enc = tokenizer(
            [flat[j][2] for j in idx], [flat[j][3] for j in idx],
            truncation=True, max_length=max_len, padding=True, return_tensors="pt",
        ).to(device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
            logits = model(**enc).logits.view(-1).float()
        scores[idx] = logits.cpu().numpy()

    per_pair: Dict[int, List[Tuple[int, float]]] = {}
    for j, (i, sid, _, _) in enumerate(flat):
        per_pair.setdefault(i, []).append((sid, float(scores[j])))

    preds: Dict[str, List[int]] = {}
    pred_scores: Dict[str, List[float]] = {}
    for i, p in enumerate(pairs):
        cand = per_pair.get(i, [])
        cand.sort(key=lambda x: (-x[1], x[0]))  # eşitlikte küçük sent_id önde
        preds[p["pair_id"]] = [sid for sid, _ in cand]
        pred_scores[p["pair_id"]] = [round(sc, 4) for _, sc in cand]
    return preds, pred_scores


def check_predictions(preds: Dict[str, List[int]], pairs: List[Dict[str, Any]]) -> None:
    """Her çift için eksiksiz tahmin bulunduğunu doğrular (eksikler sessizce 0 sayılmasın)."""
    for p in pairs:
        got = preds.get(p["pair_id"])
        assert got is not None, f"Tahmin eksik: {p['pair_id']}"
        assert sorted(got) == sorted(s["id"] for s in p["sentences"]), f"Eksik/fazla tümce: {p['pair_id']}"


def train(args, device: str) -> Path:
    all_pairs = load_pairs(Path(args.train_pairs))
    train_pairs, val_pairs = split_train_val(all_pairs, args.val_frac, args.n_claims, args.seed)
    if args.max_val_pairs and len(val_pairs) > args.max_val_pairs:
        val_pairs = random.Random(args.seed).sample(val_pairs, args.max_val_pairs)
    examples = build_examples(train_pairs, args.neg_per_pos, args.prefix_title, args.seed)
    n_pos = sum(1 for e in examples if e[2] == 1.0)
    print(f"Eğitim çifti: {len(train_pairs)} | Doğrulama çifti: {len(val_pairs)} | "
          f"Örnek: {len(examples)} (pozitif {n_pos}, negatif {len(examples) - n_pos})")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name, num_labels=1, ignore_mismatched_sizes=True
    ).to(device)

    def collate(batch):
        enc = tokenizer([b[0] for b in batch], [b[1] for b in batch], truncation=True,
                        max_length=args.max_len, padding=True, return_tensors="pt")
        enc["labels"] = torch.tensor([b[2] for b in batch], dtype=torch.float32)
        return enc

    loader = DataLoader(examples, batch_size=args.batch_size, shuffle=True, collate_fn=collate,
                        num_workers=0, generator=torch.Generator().manual_seed(args.seed))
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = len(loader) * args.epochs
    sched = get_linear_schedule_with_warmup(optim, int(total_steps * args.warmup), total_steps)
    loss_fn = torch.nn.BCEWithLogitsLoss()

    out_dir = Path(args.models_dir) / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    history = []
    best_val, t0 = -1.0, time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        running, n = 0.0, 0
        for step, batch in enumerate(loader, start=1):
            labels = batch.pop("labels").to(device)
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                logits = model(**batch).logits.view(-1)
            loss = loss_fn(logits.float(), labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            sched.step()
            optim.zero_grad(set_to_none=True)
            running += loss.item()
            n += 1
            if step % 200 == 0:
                print(f"  epoch {epoch} adım {step}/{len(loader)} kayıp {running / n:.4f} "
                      f"({time.time() - t0:.0f} s)", flush=True)

        val_preds, _ = score_pairs(model, tokenizer, val_pairs, args.prefix_title, device,
                                   max_len=args.max_len)
        val_res = evaluate_predictions(val_preds, val_pairs, n_bootstraps=200)
        m = val_res["breakdowns"]["all"]["metrics"]
        history.append({"epoch": epoch, "train_loss": round(running / max(n, 1), 4),
                        "val_hit@5": m["hit@5"], "val_hit@1": m["hit@1"], "val_mrr": m["mrr"]})
        print(f"  epoch {epoch} bitti | doğrulama Hit@5 {m['hit@5']:.4f} R@1 {m['hit@1']:.4f} "
              f"MRR {m['mrr']:.4f}", flush=True)
        # Doğrulamada en iyi epoch'u sakla (seçim train'den ayrılan doğrulama kümesinde yapılır)
        if m["mrr"] > best_val:
            best_val = m["mrr"]
            model.save_pretrained(out_dir)
            tokenizer.save_pretrained(out_dir)

    meta = {
        "run_name": args.run_name, "base_model": args.model_name, "n_claims": args.n_claims,
        "train_pairs": len(train_pairs), "val_pairs": len(val_pairs), "examples": len(examples),
        "positives": n_pos, "neg_per_pos": args.neg_per_pos, "epochs": args.epochs, "lr": args.lr,
        "batch_size": args.batch_size, "max_len": args.max_len, "warmup": args.warmup,
        "prefix_title": args.prefix_title, "seed": args.seed, "history": history,
        "train_seconds": round(time.time() - t0, 1),
        "hardware": torch.cuda.get_device_name(0) if device == "cuda" else "CPU",
        "torch_version": torch.__version__,
    }
    with open(out_dir / "train_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    return out_dir


def main():
    ap = argparse.ArgumentParser(description="FEVER cross-encoder ince ayarı")
    ap.add_argument("--train_pairs", default="data/pairs_train.jsonl")
    ap.add_argument("--eval_pairs", default="data/pairs_paper_dev.jsonl")
    ap.add_argument("--eval_split", default="paper_dev")
    ap.add_argument("--model_name", default="cross-encoder/ms-marco-MiniLM-L-6-v2")
    ap.add_argument("--run_name", default="ce_minilm")
    ap.add_argument("--models_dir", default="C:/fever_models")
    ap.add_argument("--results_dir", default="results")
    ap.add_argument("--n_claims", type=int, default=20000, help="Eğitimde kullanılacak iddia sayısı (0 = tümü)")
    ap.add_argument("--neg_per_pos", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--max_len", type=int, default=256)
    ap.add_argument("--warmup", type=float, default=0.1)
    ap.add_argument("--val_frac", type=float, default=0.05)
    ap.add_argument("--max_val_pairs", type=int, default=3000)
    ap.add_argument("--prefix_title", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max_eval_pairs", type=int, default=0, help="Duman testi için değerlendirme alt kümesi")
    ap.add_argument("--predict_only", action="store_true")
    ap.add_argument("--model_dir", default="")
    args = ap.parse_args()

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Cihaz: {device} ({torch.cuda.get_device_name(0) if device == 'cuda' else 'CPU'})")

    if args.predict_only:
        model_dir = Path(args.model_dir)
        meta = json.loads((model_dir / "train_meta.json").read_text(encoding="utf-8"))
        args.prefix_title = meta["prefix_title"]
        args.run_name = meta["run_name"]
    else:
        model_dir = train(args, device)

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device)
    eval_pairs = load_pairs(Path(args.eval_pairs))
    if args.max_eval_pairs:
        eval_pairs = eval_pairs[:args.max_eval_pairs]
    t0 = time.time()
    preds, scores = score_pairs(model, tokenizer, eval_pairs, args.prefix_title, device, max_len=args.max_len)
    infer_s = time.time() - t0
    check_predictions(preds, eval_pairs)
    res = evaluate_predictions(preds, eval_pairs)
    res["method"] = f"İnce ayarlı cross-encoder ({args.run_name})"
    res["model_dir"] = str(model_dir)
    res["inference_seconds"] = round(infer_s, 1)
    res["train_meta"] = json.loads((model_dir / "train_meta.json").read_text(encoding="utf-8"))

    rd = Path(args.results_dir)
    rd.mkdir(parents=True, exist_ok=True)
    suffix = f"{args.run_name}_{args.eval_split}" + (f"_n{args.max_eval_pairs}" if args.max_eval_pairs else "")
    with open(rd / f"preds_ft_{suffix}.json", "w", encoding="utf-8") as f:
        json.dump(preds, f)
    with open(rd / f"scores_ft_{suffix}.json", "w", encoding="utf-8") as f:
        json.dump(scores, f)
    with open(rd / f"ft_{suffix}.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    m = res["breakdowns"]["all"]["metrics"]
    print(f"{args.eval_split}: Hit@5 {m['hit@5']:.4f} {res['primary_ci_95']} | R@1 {m['hit@1']:.4f} | "
          f"MRR {m['mrr']:.4f} | çıkarım {infer_s:.1f} s")


if __name__ == "__main__":
    main()
