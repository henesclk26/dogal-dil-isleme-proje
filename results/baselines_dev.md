# Başlangıç Yöntemleri Doğrulama Sonuçları (`paper_dev`)

Bu tablo, kural tabanlı ve sözcüksel taban çizgilerinin `paper_dev` kümesi (8.079 çift) üzerindeki resmi sonuçlarını gösterir.

## 1. Genel Sonuçlar (Tüm Çiftler - 8.079 Çift)

| Yöntem | Hit@5 [%95 GA] | Frac-Recall@5 | Recall@1 | MRR |
|---|---|---|---|---|
| **Random (5 tohum)** | 0.7048 ± 0.0024 [0.6947, 0.7149] | 0.6642 | 0.2312 | 0.4326 |
| **Lead (Sayfa Sırası)** | 0.8659 [0.8584, 0.8737] | 0.8331 | 0.5870 | 0.7073 |
| **TF-IDF (Unigram)** | 0.9642 [0.9604, 0.9687] | 0.9326 | 0.7460 | 0.8400 |
| **TF-IDF (1-2 Gram)** | 0.9655 [0.9615, 0.9693] | 0.9332 | 0.7385 | 0.8345 |
| **TF-IDF (1-2 Gram, Sublinear TF)** | 0.9671 [0.9631, 0.9708] | 0.9354 | 0.7422 | 0.8372 |
| **BM25 (k1=0.9, b=0.5) [En İyi BM25]** | 0.9667 [0.9629, 0.9705] | 0.9361 | 0.7469 | 0.8422 |
| **TF-IDF (1-2 Gram, Sublinear TF) + Başlık Ön Eki** | 0.9621 [0.9580, 0.9661] | 0.9295 | 0.7684 | 0.8504 |
| **BM25 (k1=0.9, b=0.5) + Başlık Ön Eki** | 0.9629 [0.9588, 0.9671] | 0.9313 | 0.7456 | 0.8412 |

## 2. Zorlu Alt Küme Sonuçları (> 5 Tümceli Çiftler - 5.277 Çift)

| Yöntem | Hit@5 [%95 GA] | Frac-Recall@5 | Recall@1 | MRR |
|---|---|---|---|---|
| **Random (5 tohum)** | 0.5482 ± 0.0038 [0.5346, 0.5615] | 0.4860 | 0.1394 | 0.3262 |
| **Lead (Sayfa Sırası)** | 0.7948 [0.7840, 0.8054] | 0.7445 | 0.5113 | 0.6387 |
| **TF-IDF (Unigram)** | 0.9452 [0.9388, 0.9515] | 0.8967 | 0.6987 | 0.8044 |
| **TF-IDF (1-2 Gram)** | 0.9471 [0.9409, 0.9530] | 0.8977 | 0.6871 | 0.7961 |
| **TF-IDF (1-2 Gram, Sublinear TF)** | 0.9496 [0.9435, 0.9557] | 0.9010 | 0.6924 | 0.7998 |
| **BM25 (k1=0.9, b=0.5) [En İyi BM25]** | 0.9490 [0.9428, 0.9549] | 0.9021 | 0.7175 | 0.8162 |
| **TF-IDF (1-2 Gram, Sublinear TF) + Başlık Ön Eki** | 0.9420 [0.9354, 0.9483] | 0.8921 | 0.7264 | 0.8180 |
| **BM25 (k1=0.9, b=0.5) + Başlık Ön Eki** | 0.9431 [0.9369, 0.9490] | 0.8948 | 0.7326 | 0.8235 |

## 3. Parametre ve Yöntem Karşılaştırma Notları
- **BM25 Izgara Araması:** k1=0.9, b=0.5 kombinasyonu en yüksek Hit@5 değerini vermiştir.
- **Lead Taban Çizgisinin Gücü:** Wikipedia makalelerinin ilk tümceleri genellikle özeti içerdiğinden Lead güçlü bir referanstır.
- **Başlık Ön Eki Etkisi:** Tümcelerin başına 'Başlık : ' eklenmesi, zamir içeren ('He was born...') tümcelerin iddiayla eşleşmesini belirgin biçimde artırmıştır.
