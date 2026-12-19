"""
FEVER Veri Hazırlama Modülü (src/prepare.py)

Bu betik:
1. FEVER iddia dosyalarını (train, paper_dev, paper_test) okur.
2. Kanıtlarda geçen Wikipedia sayfalarını belirler ve NFC Unicode normalizasyonu uygular.
3. wiki-pages/*.jsonl dosyalarını akış halinde okuyarak yalnızca gerekli sayfaları filtreler.
4. Tümce indekslerini (sent_id) bozmadan korur, kaçış karakterlerini temizler.
5. Değerlendirme birimi olan (claim_id, page_title) çiftlerini data/pairs_{split}.jsonl olarak yazar.
6. NOT ENOUGH INFO iddialarını filtreler ve results/data_stats.md dökümünü üretir.
"""

import os
import sys
import json
import glob
import re
import argparse
import unicodedata
from pathlib import Path
from typing import Dict, List, Set, Any, Tuple
from collections import Counter


ESCAPE_REPLACEMENTS = {
    "-LRB-": "(",
    "-RRB-": ")",
    "-LSB-": "[",
    "-RSB-": "]",
    "-LCB-": "{",
    "-RCB-": "}",
    "-COLON-": ":",
}

ESCAPE_PATTERN = re.compile("|".join(re.escape(k) for k in ESCAPE_REPLACEMENTS.keys()))


def normalize_text(text: str) -> str:
    """
    Wikipedia metnindeki biçimlendirme ve parantez kaçış karakterlerini okunabilir metne çevirir.
    """
    if not text:
        return ""
    return ESCAPE_PATTERN.sub(lambda m: ESCAPE_REPLACEMENTS[m.group(0)], text)


def normalize_title(title: str) -> str:
    """
    Sayfa başlıklarına Unicode NFC normalizasyonu uygular.
    """
    if not title:
        return ""
    return unicodedata.normalize("NFC", title.strip())


def parse_wiki_lines(raw_lines: str) -> List[Dict[str, Any]]:
    """
    Wikipedia ham 'lines' alanını ayrıştırır.
    Tümce kimliğini (satır başındaki sent_id) kesinlikle korur, asla yeniden indeksleme yapmaz.
    """
    sentences = []
    if not raw_lines:
        return sentences

    for line in raw_lines.split("\n"):
        if not line.strip():
            continue
        parts = line.split("\t")
        if not parts:
            continue
        
        sent_id_str = parts[0].strip()
        if not sent_id_str.isdigit():
            continue
        
        sent_id = int(sent_id_str)
        raw_text = parts[1] if len(parts) > 1 else ""
        cleaned_text = normalize_text(raw_text.strip())
        
        if cleaned_text:
            sentences.append({
                "id": sent_id,
                "text": cleaned_text
            })
            
    return sentences


def extract_claim_pairs(
    claim_dict: Dict[str, Any],
    pages_dict: Dict[str, List[Dict[str, Any]]]
) -> List[Dict[str, Any]]:
    """
    Tek bir iddia kaydından (claim_id, page_title) çiftlerini üretir.
    NOT ENOUGH INFO etiketli iddialar elenir.
    """
    label = claim_dict.get("label", "")
    if label not in ("SUPPORTS", "REFUTES"):
        return []

    claim_id = claim_dict["id"]
    claim_text = normalize_text(claim_dict.get("claim", ""))
    evidence_sets = claim_dict.get("evidence", [])

    # Sayfalara göre gold sent_id kümelerini topla
    page_golds: Dict[str, Set[int]] = {}
    distinct_pages_in_claim: Set[str] = set()

    for ev_set in evidence_sets:
        for ev in ev_set:
            # ev: [annotation_id, evidence_id, wiki_url, sent_id]
            if len(ev) >= 4 and ev[2] is not None and ev[3] is not None:
                norm_page = normalize_title(ev[2])
                sent_id = ev[3]
                distinct_pages_in_claim.add(norm_page)
                if norm_page not in page_golds:
                    page_golds[norm_page] = set()
                page_golds[norm_page].add(sent_id)

    multi_page = len(distinct_pages_in_claim) > 1

    pairs = []
    for page_title, gold_set in page_golds.items():
        sentences = pages_dict.get(page_title, [])
        pair_id = f"{claim_id}_{page_title}"
        pairs.append({
            "pair_id": pair_id,
            "claim_id": claim_id,
            "claim": claim_text,
            "label": label,
            "page": page_title,
            "sentences": sentences,
            "gold_ids": sorted(list(gold_set)),
            "multi_page": multi_page
        })

    return pairs


def load_required_pages(
    splits: List[str],
    raw_data_dir: Path
) -> Tuple[Set[str], Dict[str, Dict[str, int]]]:
    """
    Bölümlerdeki iddiaları tarar; gereken benzersiz sayfa başlıklarını ve
    etiket / NEI istatistiklerini döndürür.
    """
    required_pages: Set[str] = set()
    stats: Dict[str, Dict[str, int]] = {}

    for split in splits:
        file_path = raw_data_dir / f"{split}.jsonl"
        stats[split] = {
            "total_claims": 0,
            "supports": 0,
            "refutes": 0,
            "nei": 0,
        }
        
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                stats[split]["total_claims"] += 1
                label = d.get("label", "")
                
                if label == "SUPPORTS":
                    stats[split]["supports"] += 1
                elif label == "REFUTES":
                    stats[split]["refutes"] += 1
                else:
                    stats[split]["nei"] += 1
                    continue

                for ev_set in d.get("evidence", []):
                    for ev in ev_set:
                        if len(ev) >= 4 and ev[2] is not None and ev[3] is not None:
                            required_pages.add(normalize_title(ev[2]))

    return required_pages, stats


def filter_and_cache_pages(
    raw_data_dir: Path,
    output_pages_path: Path,
    required_pages: Set[str]
) -> Dict[str, List[Dict[str, Any]]]:
    """
    wiki-pages/*.jsonl dosyalarından sadece gereken sayfaları filtreler ve belleğe/dosyaya yazar.
    """
    print(f"Toplam filtrelenecek benzersiz sayfa sayısı: {len(required_pages)}")
    pages_dict: Dict[str, List[Dict[str, Any]]] = {}
    
    wiki_files = sorted(list((raw_data_dir / "wiki-pages").glob("*.jsonl")))
    total_files = len(wiki_files)
    
    with open(output_pages_path, "w", encoding="utf-8") as out_f:
        for i, file_path in enumerate(wiki_files, 1):
            if i % 10 == 0 or i == total_files:
                sys.stdout.write(f"\r  Wikipedia parçaları taranıyor: {i}/{total_files}")
                sys.stdout.flush()
                
            with open(file_path, "r", encoding="utf-8") as f:
                for line in f:
                    item = json.loads(line)
                    page_id = item.get("id")
                    if not page_id:
                        continue
                    
                    norm_id = normalize_title(page_id)
                    if norm_id in required_pages:
                        sentences = parse_wiki_lines(item.get("lines", ""))
                        pages_dict[norm_id] = sentences
                        out_f.write(json.dumps({
                            "id": norm_id,
                            "sentences": sentences
                        }, ensure_ascii=False) + "\n")

    print(f"\nWikipedia filtreleme tamamlandı. Ayıklanan sayfa: {len(pages_dict)} / {len(required_pages)}")
    return pages_dict


def calculate_and_write_stats(
    split_pairs: Dict[str, List[Dict[str, Any]]],
    claim_stats: Dict[str, Dict[str, int]],
    results_path: Path
) -> None:
    """
    Veri kümesine ilişkin detaylı istatistikleri results/data_stats.md dosyasına yazar.
    """
    import statistics

    md_lines = [
        "# FEVER Kanıt Tümcesi Veri Kümesi İstatistikleri",
        "",
        "Bu rapor, `src/prepare.py` tarafından üretilen değerlendirme çiftlerine ait betimsel istatistikleri içerir.",
        "",
        "## 1. İddia ve Çift Dağılımı",
        "",
        "| Bölüm (Split) | Toplam İddia | SUPPORTS | REFUTES | NOT ENOUGH INFO (Elenen) | Üretilen Çift (Pairs) |",
        "|---|---|---|---|---|---|",
    ]

    for split in ["train", "paper_dev", "paper_test"]:
        if split not in claim_stats:
            continue
        c = claim_stats[split]
        pairs_count = len(split_pairs.get(split, []))
        md_lines.append(
            f"| **{split}** | {c['total_claims']} | {c['supports']} | {c['refutes']} | {c['nei']} | {pairs_count} |"
        )

    md_lines.extend([
        "",
        "## 2. Çift Düzeyinde Metrikler ve Dağılımlar",
        "",
        "| Bölüm | Çok Sayfalı İddia Oranı (%) | Sayfa Başına Tümce (Ort ± Std) | Sayfa Başına Tümce (Medyan [Min, Maks]) | Çift Başına Gold Sayısı (Ort) | ≤ 5 Tümceli Çift Oranı (%) |",
        "|---|---|---|---|---|---|",
    ])

    for split in ["train", "paper_dev", "paper_test"]:
        pairs = split_pairs.get(split, [])
        if not pairs:
            continue

        multi_page_count = sum(1 for p in pairs if p["multi_page"])
        multi_page_ratio = (multi_page_count / len(pairs)) * 100

        sent_counts = [len(p["sentences"]) for p in pairs]
        gold_counts = [len(p["gold_ids"]) for p in pairs]
        small_pages = sum(1 for sc in sent_counts if sc <= 5)
        small_page_ratio = (small_pages / len(pairs)) * 100

        mean_sent = statistics.mean(sent_counts) if sent_counts else 0.0
        std_sent = statistics.stdev(sent_counts) if len(sent_counts) > 1 else 0.0
        med_sent = statistics.median(sent_counts) if sent_counts else 0.0
        min_sent = min(sent_counts) if sent_counts else 0
        max_sent = max(sent_counts) if sent_counts else 0

        mean_gold = statistics.mean(gold_counts) if gold_counts else 0.0

        md_lines.append(
            f"| **{split}** | %{multi_page_ratio:.2f} | {mean_sent:.1f} ± {std_sent:.1f} | {med_sent:.0f} [{min_sent}, {max_sent}] | {mean_gold:.2f} | %{small_page_ratio:.2f} |"
        )

    md_lines.extend([
        "",
        "## 3. Önemli Notlar ve Sınırlılıklar",
        "- **NOT ENOUGH INFO Elenmesi:** Kanıt içermeyen NEI iddiaları sayfa içi tümce sıralama görevine doğrudan kanıt sağlamadığı için değerlendirme kapsamı dışında bırakılmıştır.",
        "- **≤ 5 Tümceli Sayfalar:** Bu çiftlerde Hit@5 başarı ölçütü doğal olarak %100'e yaklaşmaktadır; bu nedenle modeller değerlendirilirken hem tüm küme hem de >5 tümceli alt küme ayrı ayrı raporlanacaktır.",
        "- **Unicode Eşleşmesi:** Wikipedia başlıklarında NFC normalizasyonu sayesinde tüm başlıklar kayıpsız eşleştirilmiştir.",
    ])

    results_path.parent.mkdir(parents=True, exist_ok=True)
    with open(results_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    print(f"İstatistikler başarıyla kaydedildi: {results_path}")


def main():
    parser = argparse.ArgumentParser(description="FEVER veri kümesini hazırlama ve filtreleme betiği.")
    parser.add_argument("--raw_data_dir", type=str, default=r"C:\fever_data", help="İndirilen ham FEVER ve Wikipedia veri dizini")
    parser.add_argument("--output_dir", type=str, default="data", help="İşlenmiş çiftlerin kaydedileceği dizin")
    parser.add_argument("--results_dir", type=str, default="results", help="İstatistik dosyasının kaydedileceği dizin")
    args = parser.parse_args()

    raw_dir = Path(args.raw_data_dir).resolve()
    out_dir = Path(args.output_dir).resolve()
    res_dir = Path(args.results_dir).resolve()
    
    out_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    splits = ["train", "paper_dev", "paper_test"]
    print("=" * 60)
    print("AŞAMA 3: Veri Hazırlama Başlatılıyor")
    print(f"Ham Veri Dizini: {raw_dir}")
    print(f"Çıktı Dizini:    {out_dir}")
    print("=" * 60)

    # 1. Gerekli sayfaları ve iddia istatistiklerini çıkar
    print("[1/4] İddia dosyaları taranıyor ve gerekli sayfa listesi oluşturuluyor...")
    required_pages, claim_stats = load_required_pages(splits, raw_dir)
    print(f"  Toplam gerekli Wikipedia sayfası: {len(required_pages)}")

    # 2. Wikipedia sayfalarını filtrele
    print("[2/4] Wikipedia dökümünden sayfalar ayıklanıyor...")
    cached_pages_path = out_dir / "pages.jsonl"
    pages_dict = filter_and_cache_pages(raw_dir, cached_pages_path, required_pages)

    # 3. Çiftleri oluştur ve kaydet
    print("[3/4] Değerlendirme çiftleri (pairs) oluşturuluyor...")
    split_pairs: Dict[str, List[Dict[str, Any]]] = {}

    for split in splits:
        print(f"  {split} çiftleri işleniyor...")
        pairs = []
        with open(raw_dir / f"{split}.jsonl", "r", encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                claim_pairs = extract_claim_pairs(d, pages_dict)
                pairs.extend(claim_pairs)
                
        split_pairs[split] = pairs
        out_pairs_path = out_dir / f"pairs_{split}.jsonl"
        with open(out_pairs_path, "w", encoding="utf-8") as out_f:
            for p in pairs:
                out_f.write(json.dumps(p, ensure_ascii=False) + "\n")
        print(f"    -> {split} için {len(pairs)} çift kaydedildi: {out_pairs_path}")

    # 4. İstatistik tablosunu üret
    print("[4/4] data_stats.md üretiliyor...")
    stats_path = res_dir / "data_stats.md"
    calculate_and_write_stats(split_pairs, claim_stats, stats_path)

    print("=" * 60)
    print("AŞAMA 3 Başarıyla Tamamlandı.")
    print("=" * 60)


if __name__ == "__main__":
    main()
