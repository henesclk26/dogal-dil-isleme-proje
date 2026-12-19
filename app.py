"""
Kanıt tümcesi işaretleme demosu (Gradio) — Aşama 10 (opsiyonel)

Kullanıcı bir iddia ve Wikipedia sayfa başlığı girer; sayfanın tümceleri ince ayarlı
cross-encoder ile skorlanır, ilk 5 tümce vurgulanır.

Çalıştırma:
  python app.py                       # http://127.0.0.1:7860
  python app.py --model_dir C:/fever_models/lc_all

Not: Sayfalar data/pages.jsonl dosyasından gelir (yalnızca FEVER iddialarında geçen ~14.5 bin sayfa).
"""

import sys
import json
import html
import argparse
from pathlib import Path

import torch
import gradio as gr
from transformers import AutoTokenizer, AutoModelForSequenceClassification

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.train_ce import score_pairs  # noqa: E402
from src.prepare import normalize_text  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model_dir", default="")
ap.add_argument("--pages", default="data/pages.jsonl")
ap.add_argument("--port", type=int, default=7860)
args = ap.parse_args()

frozen_path = Path("results/frozen_methods.json")
model_dir = args.model_dir or json.loads(frozen_path.read_text(encoding="utf-8"))["cross_encoder_finetuned"]["model_dir"]
meta = json.loads((Path(model_dir) / "train_meta.json").read_text(encoding="utf-8"))
device = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(model_dir)
model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device)

PAGES = {}
with open(args.pages, encoding="utf-8") as f:
    for line in f:
        p = json.loads(line)
        PAGES[p["id"]] = p["sentences"]
TITLE_LOOKUP = {normalize_text(t).replace("_", " ").lower(): t for t in PAGES}

EXAMPLES = []
dev = Path("data/pairs_paper_dev.jsonl")
if dev.exists():
    with open(dev, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i in (0, 1, 7, 15, 40):
                p = json.loads(line)
                EXAMPLES.append([p["claim"], normalize_text(p["page"]).replace("_", " ")])


def resolve(title: str):
    t = title.strip()
    if t in PAGES:
        return t
    return TITLE_LOOKUP.get(t.replace("_", " ").lower())


def run(claim: str, title: str):
    page = resolve(title)
    if not claim.strip():
        return "<p>Lütfen bir iddia girin.</p>"
    if page is None:
        return f"<p>Sayfa bulunamadı: <b>{html.escape(title)}</b>. (Demo yalnızca FEVER iddialarında geçen sayfaları içerir.)</p>"
    pair = {"pair_id": "demo", "claim": claim, "page": page, "sentences": PAGES[page]}
    preds, scores = score_pairs(model, tok, [pair], meta["prefix_title"], device)
    rank = {sid: (r, sc) for r, (sid, sc) in enumerate(zip(preds["demo"], scores["demo"]), start=1)}
    rows = []
    for s in PAGES[page]:
        r, sc = rank[s["id"]]
        top = r <= 5
        style = ("background:#fff3c4;color:#1f1f1e;border-left:4px solid #eda100;" if r == 1 else
                 "background:#eef5fd;color:#1f1f1e;border-left:4px solid #2a78d6;" if top else
                 "opacity:0.6;border-left:4px solid transparent;")
        badge = f"<span style='color:inherit'>#{r}</span> · skor {sc:.2f}" if top else f"#{r}"
        rows.append(f"<div style='padding:6px 10px;margin:4px 0;{style}'><small style='color:inherit;font-weight:600'>{badge} · tümce {s['id']}</small><br>"
                    f"{html.escape(normalize_text(s['text']))}</div>")
    head = (f"<p><b>Sayfa:</b> {html.escape(normalize_text(page))} · {len(PAGES[page])} tümce · "
            f"sarı = 1. sıra, mavi = ilk 5</p>")
    return head + "".join(rows)


with gr.Blocks(title="Kanıt Tümcesi İşaretleme") as demo:
    gr.Markdown("## İddianın kanıt tümcesini işaretleme (FEVER)\nBir iddia ve Wikipedia sayfa başlığı girin; "
                "model sayfadaki tümceleri sıralar ve iddiayı destekleme/çürütme olasılığı en yüksek 5 tümceyi vurgular.")
    claim = gr.Textbox(label="İddia (İngilizce)")
    title = gr.Textbox(label="Wikipedia sayfa başlığı", placeholder="ör. Soul Food (film)")
    btn = gr.Button("Kanıtı bul")
    out = gr.HTML()
    btn.click(run, [claim, title], out)
    if EXAMPLES:
        gr.Examples(EXAMPLES, [claim, title])
    gr.Markdown(f"<small>Model: `{Path(model_dir).name}` (temel: {meta['base_model']}), cihaz: {device}. "
                "Veri: FEVER (Thorne ve ark., 2018), Wikipedia içeriği CC BY-SA 3.0.</small>")

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=args.port)
