# İnce Ayarlı Cross-Encoder — `paper_dev` Sonuçları ve Seçim

Başlangıç modeli: `cross-encoder/ms-marco-MiniLM-L-6-v2`. Ortak ayarlar: 1 epoch, lr 2e-5, batch 32, max_len 256, warmup %10, pozitif başına 4 sayfa içi negatif, tohum 42, bf16. Doğrulama: train iddialarının %5'inden 3.000 çift (iddia düzeyinde ayrık).

| Koşu | Eğitim iddiası | Örnek | Başlık ön eki | Eğitim (s) | Hit@5 [%95 GA] | Hit@1 | MRR | >5 tümce Hit@5 |
|---|---|---|---|---|---|---|---|---|
| lc_2000 | 2000 | 13501 | hayır | 20.3 | 0.9922 [0.9900, 0.9939] | 0.8792 | 0.9291 | 0.9881 |
| lc_10000 | 10000 | 69705 | hayır | 106.3 | 0.9950 [0.9933, 0.9965] | 0.9105 | 0.9483 | 0.9924 |
| lc_30000 | 30000 | 214040 | hayır | 231.4 | 0.9942 [0.9924, 0.9958] | 0.9192 | 0.9536 | 0.9911 |
| lc_all | tümü (132940 çift) | 746480 | hayır | 769.1 | 0.9964 [0.9950, 0.9976] | 0.9270 | 0.9580 | 0.9945 |
| prefix_30000 | 30000 | 214040 | evet | 229.4 | 0.9962 [0.9948, 0.9974] | 0.9251 | 0.9574 | 0.9941 |
| prefix_all | tümü (132940 çift) | 746480 | evet | 786.1 | 0.9965 [0.9953, 0.9978] | 0.9319 | 0.9612 | 0.9947 |

Hibrit BM25 + `prefix_all` (RRF k=60): Hit@5 0.9911 [0.989, 0.9929], Hit@1 0.8564, MRR 0.9174.

## Eşleştirilmiş bootstrap karşılaştırmaları (paper_dev, 1000 örneklem)

| A | B | Ölçüt | A − B | p |
|---|---|---|---|---|
| prefix_all | bm25 | hit@5 | +0.0298 | 0.0 |
| prefix_all | bm25 | mrr | +0.1190 | 0.0 |
| prefix_all | ce_zeroshot | hit@5 | +0.0260 | 0.0 |
| prefix_all | ce_zeroshot | mrr | +0.1211 | 0.0 |
| prefix_all | lc_2000 | hit@5 | +0.0043 | 0.0 |
| prefix_all | lc_2000 | mrr | +0.0322 | 0.0 |
| prefix_all | lc_10000 | hit@5 | +0.0015 | 0.045 |
| prefix_all | lc_10000 | mrr | +0.0129 | 0.0 |
| prefix_all | lc_30000 | hit@5 | +0.0024 | 0.0 |
| prefix_all | lc_30000 | mrr | +0.0076 | 0.0 |
| prefix_all | lc_all | hit@5 | +0.0001 | 0.921 |
| prefix_all | lc_all | mrr | +0.0032 | 0.0 |
| prefix_all | prefix_30000 | hit@5 | +0.0004 | 0.55 |
| prefix_all | prefix_30000 | mrr | +0.0038 | 0.001 |
| hybrid_bm25_prefix_all | prefix_all | hit@5 | -0.0054 | 0.0 |
| hybrid_bm25_prefix_all | prefix_all | mrr | -0.0438 | 0.0 |

**Seçim (en yüksek dev MRR):** `prefix_all`. Nihai test için dondurulan model budur. Not: Birincil ölçüt Hit@5'te en iyi koşular birbirinden anlamlı biçimde ayrılmadığı için seçim dev MRR'ına göre yapılmıştır. Bu kural koşu sonuçlarının çoğu görüldükten sonra belirlenmiş, paper_test'ten önce sabitlenmiştir.
