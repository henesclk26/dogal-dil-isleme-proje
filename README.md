# İddianın Kanıt Tümcesini İşaretleme (FEVER)

Lisans Doğal Dil İşleme dersi dönem projesi. Bir iddia (*claim*) ve iddiayla ilgili Wikipedia sayfası verildiğinde, sayfadaki tümceleri sıralayıp iddiayı **destekleyen veya çürüten** kanıt tümcesini en üste çıkarır. Amaç, okuyucunun bir kararın hangi metne dayandığını görebilmesidir.

- **Görev:** Sayfa içi kanıt tümcesi sıralama. Sayfa önceden verilmiştir.
- **Veri:** FEVER (Thorne ve ark., 2018). Değerlendirmede `paper_dev` ve `paper_test` kullanılır.
- **Birincil ölçüt:** Hit@5, yani ilk 5 tümcede en az bir gold kanıt tümcesinin bulunma oranı ("Recall@5 (any)"). İkincil ölçütler Frac-Recall@5, Hit@1, Hit@3 ve MRR'dir. Ölçütler %95 bootstrap güven aralığıyla verilir.
- **Kapsam dışı:** Bütün Wikipedia'da sayfa arama (doküman getirme) ve iddianın SUPPORTS/REFUTES olarak sınıflandırılması.

## Sonuçlar

Nihai sonuçlar `paper_test` kümesindedir (7.937 çift, NOT ENOUGH INFO hariç). Tablo [results/final_table_paper_test.md](results/final_table_paper_test.md) dosyasındadır ve `src/make_tables.py` tarafından otomatik üretilir. Geliştirme kümesi sonuçları:

- [results/baselines_dev.md](results/baselines_dev.md)
- [results/dense_dev.md](results/dense_dev.md)
- [results/finetune_dev.md](results/finetune_dev.md)

Yöntem seçimi ve hiperparametreler yalnızca `paper_dev` üzerinde belirlendi. `paper_test` dondurulmuş yöntem listesiyle ([results/frozen_methods.json](results/frozen_methods.json)) bir kez çalıştırıldı.

## Kurulum

Python 3.14 ile test edildi. GPU (CUDA) isteğe bağlıdır; ince ayar için önerilir.

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

`requirements.txt` CPU/CUDA ayrımı yapmaz. CUDA'lı PyTorch için örnek: `pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cu132`. Bu proje RTX 4060 Laptop (8 GB) ve `torch 2.15.0+cu132` ile çalıştırıldı.

## Veri (depoda yoktur)

FEVER verisi depoya yüklenmez. Aşağıdaki betik resmî kaynaktan (https://fever.ai/dataset/fever.html) indirir:

```powershell
python scripts/download_data.py --data_dir C:\fever_data
```

İndirilen dosyalar `train.jsonl`, `paper_dev.jsonl`, `paper_test.jsonl` ve `wiki-pages.zip` (Haziran 2017 Wikipedia dökümü, yaklaşık 1,6 GB). Büyük dosyaları OneDrive gibi senkronize klasörlerin dışında tutmanız önerilir.

## Çalıştırma adımları

| Aşama | Komut | Çıktı |
|---|---|---|
| Veri hazırlama | `python src/prepare.py --raw_data_dir C:\fever_data` | `data/pairs_*.jsonl`, `data/pages.jsonl`, `results/data_stats.md` |
| Birim testleri | `python -m pytest -q tests` | 15 test |
| Başlangıç yöntemleri (dev) | `python src/baselines.py --pairs data/pairs_paper_dev.jsonl` | `results/baselines_dev.md` |
| Sıfır atış sinirsel yöntemler (dev) | `python src/dense.py --pairs data/pairs_paper_dev.jsonl` | `results/dense_dev.md` |
| Cross-encoder ince ayarı (dev, tüm koşular) | `bash scripts/run_finetune_experiments.sh` | `C:/fever_models/<koşu>`, `results/ft_*_paper_dev.json` |
| Yalnızca seçilen model | `python src/train_ce.py --run_name prefix_all --n_claims 0 --prefix_title` | `C:/fever_models/prefix_all` |
| Dev seçim tablosu | `python src/select_dev.py` | `results/finetune_dev.md` |
| Nihai değerlendirme | `python src/final_eval.py --split paper_test --force` | `results/final/summary_paper_test.json` |
| Örtüşme analizi | `python src/overlap_analysis.py --split paper_test --final_dir results/final` | `results/overlap_*.md` |
| Tablolar ve şekiller | `python src/make_tables.py --split paper_test` | `results/final_table_paper_test.md`, `docs/fig_*.png` |
| Hata analizi | `python src/error_analysis.py --split paper_test` | `results/error_analysis_paper_test.{md,csv}` |
| Demo (isteğe bağlı) | `python app.py` | http://127.0.0.1:7860 |

**Notlar:**
- **Model ağırlıkları depoda yoktur** (`.gitignore`). `final_eval.py` ve `app.py`, `results/frozen_methods.json` dosyasındaki `C:/fever_models/prefix_all` klasörünü kullanır. Bu yüzden önce "Yalnızca seçilen model" komutunu çalıştırın; farklı bir klasör kullanıyorsanız `--models_dir` ile verin ve `frozen_methods.json` dosyasındaki yolu güncelleyin.
- **Yeniden eğitim:** Sabit tohumla (42) yapılır. Ancak GPU sayısal belirsizliği nedeniyle ağırlıklar ve sonuçlar birebir aynı çıkmayabilir.
- **Süre:** RTX 4060 Laptop'ta tüm train ile bir epoch 786 saniye (yaklaşık 13 dakika) sürdü.
- **`--force`:** `paper_test` bu projede bir kez çalıştırıldı (`results/final/paper_test.DONE` işareti). Yeniden üretmek için `--force` gerekir.

## Dizin yapısı

```text
├── app.py             # Gradio demosu
├── data/              # Hazırlanmış veri (depoya eklenmez)
├── docs/              # Şekiller, rapor taslağı, ekran görüntüleri
├── logs/              # Plan/gerçekleşen, katkılar, YZ kullanımı
├── results/           # Metrik JSON'ları, tahminler, tablolar
├── scripts/           # Veri indirme, deney betikleri
├── src/               # prepare, evaluate, baselines, dense, train_ce, final_eval, make_tables,
│                      # overlap_analysis, error_analysis
└── tests/             # Birim testleri
```

## Kaynaklar ve lisanslar

- **FEVER:** Thorne, J., Vlachos, A., Christodoulopoulos, C., Mittal, A. (2018). *FEVER: a large-scale dataset for Fact Extraction and VERification*. NAACL-HLT. Notlar Wikipedia içeriği taşır ve Wikipedia telif politikasına, bu yoksa CC BY-SA 3.0'a tabidir (https://fever.ai/download/fever/license.html).
- **Hazır modeller (Hugging Face):**
  - `sentence-transformers/all-MiniLM-L6-v2`
  - `sentence-transformers/multi-qa-MiniLM-L6-cos-v1`
  - `cross-encoder/ms-marco-MiniLM-L-6-v2` (ince ayarın başlangıç modeli)
- **Kütüphaneler:** PyTorch, Hugging Face Transformers, sentence-transformers, scikit-learn, rank_bm25, NumPy, matplotlib, Gradio. Sürümler `requirements.txt` dosyasındadır.
- **Kişisel veri:** İddialar annotatörlerce yazılmıştır, kaynak metinler kamuya açık Wikipedia sayfalarıdır. Projede ek kişisel veri toplanmamıştır.
- **Üretken yapay zekâ kullanımı:** [logs/yapay_zeka_kullanimi.md](logs/yapay_zeka_kullanimi.md)
- **Kod lisansı:** MIT ([LICENSE](LICENSE))
