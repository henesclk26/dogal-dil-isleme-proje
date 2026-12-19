# Nihai Sonuçlar (`paper_test`, 7937 çift)

Donanım: NVIDIA GeForce RTX 4060 Laptop GPU · PyTorch 2.15.0+cu132 · Zaman: 2026-11-19T10:59:03
Bu tablo `src/make_tables.py` tarafından `results/final/summary_paper_test.json` dosyasından üretilmiştir.

## 1. Tüm çiftler

| Yöntem | Hit@5 [%95 GA] | Frac-Recall@5 | Hit@1 | Hit@3 | MRR | Süre (s) |
|---|---|---|---|---|---|---|
| Rastgele | 0.6613 [0.6514, 0.6720] | 0.6174 | 0.2047 | 0.4887 | 0.4019 | 0.4 |
| Lead (sayfa sırası) | 0.8213 [0.8126, 0.8298] | 0.7863 | 0.5466 | 0.7345 | 0.6671 | 0.0 |
| TF-IDF (1-2 gram, sublinear) | 0.9583 [0.9539, 0.9628] | 0.9252 | 0.7267 | 0.9124 | 0.8263 | 11.0 |
| BM25 (k1=0.9, b=0.5) | 0.9583 [0.9540, 0.9630] | 0.9250 | 0.7460 | 0.9205 | 0.8398 | 1.5 |
| Bi-encoder (MiniLM + başlık) | 0.9517 [0.9468, 0.9565] | 0.9205 | 0.6985 | 0.8943 | 0.8052 | 25.6 |
| Cross-encoder (sıfır atış) | 0.9691 [0.9652, 0.9729] | 0.9378 | 0.7465 | 0.9229 | 0.8410 | 28.5 |
| Cross-encoder (ince ayarlı) | 0.9937 [0.9919, 0.9955] | 0.9756 | 0.9173 | 0.9861 | 0.9519 | 16.9 |
| Hibrit BM25 + bi-encoder (RRF) | 0.9684 [0.9643, 0.9723] | 0.9391 | 0.7646 | 0.9320 | 0.8537 | 0.0 |
| Hibrit BM25 + CE sıfır atış (RRF) | 0.9747 [0.9710, 0.9781] | 0.9440 | 0.7444 | 0.9359 | 0.8452 | 0.0 |
| Hibrit BM25 + CE ince ayarlı (RRF) | 0.9874 [0.9850, 0.9898] | 0.9642 | 0.8457 | 0.9684 | 0.9090 | 0.0 |

Rastgele satırı ilk tohumdur; 5 tohum ortalaması: Hit@5 0.6624 (std 0.0021), Hit@1 0.2035, MRR 0.4027.

## 2. Yalnızca >5 tümceli sayfalar (5639 çift)

| Yöntem | Hit@5 [%95 GA] | Frac-Recall@5 | Hit@1 | MRR |
|---|---|---|---|---|
| Rastgele | 0.5233 [0.5109, 0.5366] | 0.4615 | 0.1309 | 0.3129 |
| Lead (sayfa sırası) | 0.7485 [0.7372, 0.7602] | 0.6993 | 0.4761 | 0.5997 |
| TF-IDF (1-2 gram, sublinear) | 0.9413 [0.9349, 0.9475] | 0.8947 | 0.6902 | 0.7973 |
| BM25 (k1=0.9, b=0.5) | 0.9413 [0.9346, 0.9473] | 0.8944 | 0.7322 | 0.8242 |
| Bi-encoder (MiniLM + başlık) | 0.9321 [0.9257, 0.9383] | 0.8881 | 0.6638 | 0.7770 |
| Cross-encoder (sıfır atış) | 0.9566 [0.9509, 0.9619] | 0.9125 | 0.7239 | 0.8209 |
| Cross-encoder (ince ayarlı) | 0.9911 [0.9885, 0.9933] | 0.9657 | 0.9044 | 0.9435 |
| Hibrit BM25 + bi-encoder (RRF) | 0.9555 [0.9502, 0.9606] | 0.9143 | 0.7468 | 0.8370 |
| Hibrit BM25 + CE sıfır atış (RRF) | 0.9644 [0.9596, 0.9690] | 0.9212 | 0.7264 | 0.8284 |
| Hibrit BM25 + CE ince ayarlı (RRF) | 0.9823 [0.9784, 0.9855] | 0.9497 | 0.8351 | 0.8994 |

## 3. Kırılımlar (Hit@5)

| Yöntem | ≤5 (n=2298) | 6–20 (n=5002) | 21–50 (n=637) | SUPPORTS (n=3992) | REFUTES (n=3945) | tek sayfa (n=5819) | çok sayfa (n=2118) |
|---|---|---|---|---|---|---|---|
| Rastgele | 1.0000 | 0.5534 | 0.2873 | 0.6563 | 0.6664 | 0.6527 | 0.6851 |
| Lead (sayfa sırası) | 1.0000 | 0.7633 | 0.6327 | 0.8014 | 0.8416 | 0.7893 | 0.9093 |
| TF-IDF (1-2 gram, sublinear) | 1.0000 | 0.9448 | 0.9137 | 0.9624 | 0.9541 | 0.9725 | 0.9193 |
| BM25 (k1=0.9, b=0.5) | 1.0000 | 0.9440 | 0.9199 | 0.9637 | 0.9529 | 0.9728 | 0.9183 |
| Bi-encoder (MiniLM + başlık) | 1.0000 | 0.9402 | 0.8681 | 0.9572 | 0.9463 | 0.9751 | 0.8876 |
| Cross-encoder (sıfır atış) | 1.0000 | 0.9588 | 0.9388 | 0.9767 | 0.9615 | 0.9770 | 0.9476 |
| Cross-encoder (ince ayarlı) | 1.0000 | 0.9922 | 0.9827 | 0.9955 | 0.9919 | 0.9950 | 0.9901 |
| Hibrit BM25 + bi-encoder (RRF) | 1.0000 | 0.9580 | 0.9356 | 0.9737 | 0.9630 | 0.9856 | 0.9212 |
| Hibrit BM25 + CE sıfır atış (RRF) | 1.0000 | 0.9678 | 0.9372 | 0.9780 | 0.9714 | 0.9828 | 0.9523 |
| Hibrit BM25 + CE ince ayarlı (RRF) | 1.0000 | 0.9836 | 0.9717 | 0.9897 | 0.9850 | 0.9905 | 0.9788 |

Hit@5 = 0 olan çift sayısı: Rastgele: 2688; Lead (sayfa sırası): 1418; TF-IDF (1-2 gram, sublinear): 331; BM25 (k1=0.9, b=0.5): 331; Bi-encoder (MiniLM + başlık): 383; Cross-encoder (sıfır atış): 245; Cross-encoder (ince ayarlı): 50; Hibrit BM25 + bi-encoder (RRF): 251; Hibrit BM25 + CE sıfır atış (RRF): 201; Hibrit BM25 + CE ince ayarlı (RRF): 100.

## 4. Eşleştirilmiş bootstrap karşılaştırmaları (1000 örneklem)

| A | B | Ölçüt | A − B | p |
|---|---|---|---|---|
| Cross-encoder (ince ayarlı) | BM25 (k1=0.9, b=0.5) | hit@5 | +0.0354 | 0.0 |
| Cross-encoder (ince ayarlı) | BM25 (k1=0.9, b=0.5) | mrr | +0.1121 | 0.0 |
| Cross-encoder (ince ayarlı) | Cross-encoder (sıfır atış) | hit@5 | +0.0246 | 0.0 |
| Cross-encoder (ince ayarlı) | Cross-encoder (sıfır atış) | mrr | +0.1110 | 0.0 |
| Cross-encoder (ince ayarlı) | Lead (sayfa sırası) | hit@5 | +0.1724 | 0.0 |
| Cross-encoder (ince ayarlı) | Lead (sayfa sırası) | mrr | +0.2848 | 0.0 |
| Cross-encoder (sıfır atış) | BM25 (k1=0.9, b=0.5) | hit@5 | +0.0108 | 0.0 |
| Cross-encoder (sıfır atış) | BM25 (k1=0.9, b=0.5) | mrr | +0.0012 | 0.709 |
| BM25 (k1=0.9, b=0.5) | TF-IDF (1-2 gram, sublinear) | hit@5 | +0.0000 | 1.0 |
| BM25 (k1=0.9, b=0.5) | TF-IDF (1-2 gram, sublinear) | mrr | +0.0135 | 0.0 |
| Hibrit BM25 + CE ince ayarlı (RRF) | Cross-encoder (ince ayarlı) | hit@5 | -0.0063 | 0.0 |
| Hibrit BM25 + CE ince ayarlı (RRF) | Cross-encoder (ince ayarlı) | mrr | -0.0430 | 0.0 |
| Hibrit BM25 + bi-encoder (RRF) | BM25 (k1=0.9, b=0.5) | hit@5 | +0.0101 | 0.0 |
| Hibrit BM25 + bi-encoder (RRF) | BM25 (k1=0.9, b=0.5) | mrr | +0.0138 | 0.0 |
