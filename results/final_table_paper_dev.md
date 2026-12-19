# Nihai Sonuçlar (`paper_dev`, 8079 çift)

Donanım: NVIDIA GeForce RTX 4060 Laptop GPU · PyTorch 2.15.0+cu132 · Zaman: 2026-11-19T10:57:23
Bu tablo `src/make_tables.py` tarafından `results/final/summary_paper_dev.json` dosyasından üretilmiştir.

## 1. Tüm çiftler

| Yöntem | Hit@5 [%95 GA] | Frac-Recall@5 | Hit@1 | Hit@3 | MRR | Süre (s) |
|---|---|---|---|---|---|---|
| Rastgele | 0.7071 [0.6969, 0.7172] | 0.6665 | 0.2318 | 0.5301 | 0.4339 | 0.4 |
| Lead (sayfa sırası) | 0.8659 [0.8584, 0.8737] | 0.8331 | 0.5870 | 0.7848 | 0.7073 | 0.0 |
| TF-IDF (1-2 gram, sublinear) | 0.9671 [0.9631, 0.9708] | 0.9354 | 0.7422 | 0.9177 | 0.8372 | 10.8 |
| BM25 (k1=0.9, b=0.5) | 0.9667 [0.9629, 0.9705] | 0.9361 | 0.7469 | 0.9256 | 0.8422 | 1.4 |
| Bi-encoder (MiniLM + başlık) | 0.9548 [0.9505, 0.9593] | 0.9239 | 0.6860 | 0.8973 | 0.7993 | 23.2 |
| Cross-encoder (sıfır atış) | 0.9705 [0.9668, 0.9741] | 0.9408 | 0.7433 | 0.9267 | 0.8401 | 24.7 |
| Cross-encoder (ince ayarlı) | 0.9965 [0.9953, 0.9978] | 0.9788 | 0.9319 | 0.9896 | 0.9612 | 14.9 |
| Hibrit BM25 + bi-encoder (RRF) | 0.9771 [0.9738, 0.9803] | 0.9487 | 0.7563 | 0.9411 | 0.8519 | 0.0 |
| Hibrit BM25 + CE sıfır atış (RRF) | 0.9792 [0.9760, 0.9822] | 0.9495 | 0.7461 | 0.9464 | 0.8481 | 0.0 |
| Hibrit BM25 + CE ince ayarlı (RRF) | 0.9911 [0.9890, 0.9929] | 0.9685 | 0.8564 | 0.9757 | 0.9174 | 0.0 |

Rastgele satırı ilk tohumdur; 5 tohum ortalaması: Hit@5 0.7048 (std 0.0024), Hit@1 0.2312, MRR 0.4326.

## 2. Yalnızca >5 tümceli sayfalar (5277 çift)

| Yöntem | Hit@5 [%95 GA] | Frac-Recall@5 | Hit@1 | MRR |
|---|---|---|---|---|
| Rastgele | 0.5516 [0.5382, 0.5651] | 0.4895 | 0.1446 | 0.3305 |
| Lead (sayfa sırası) | 0.7948 [0.7840, 0.8054] | 0.7445 | 0.5113 | 0.6387 |
| TF-IDF (1-2 gram, sublinear) | 0.9496 [0.9435, 0.9557] | 0.9010 | 0.6924 | 0.7998 |
| BM25 (k1=0.9, b=0.5) | 0.9490 [0.9428, 0.9549] | 0.9021 | 0.7175 | 0.8162 |
| Bi-encoder (MiniLM + başlık) | 0.9308 [0.9240, 0.9375] | 0.8835 | 0.6458 | 0.7667 |
| Cross-encoder (sıfır atış) | 0.9549 [0.9494, 0.9606] | 0.9094 | 0.7097 | 0.8116 |
| Cross-encoder (ince ayarlı) | 0.9947 [0.9924, 0.9966] | 0.9675 | 0.9191 | 0.9530 |
| Hibrit BM25 + bi-encoder (RRF) | 0.9649 [0.9596, 0.9695] | 0.9214 | 0.7319 | 0.8312 |
| Hibrit BM25 + CE sıfır atış (RRF) | 0.9682 [0.9632, 0.9727] | 0.9228 | 0.7144 | 0.8227 |
| Hibrit BM25 + CE ince ayarlı (RRF) | 0.9864 [0.9829, 0.9894] | 0.9518 | 0.8382 | 0.9040 |

## 3. Kırılımlar (Hit@5)

| Yöntem | ≤5 (n=2802) | 6–20 (n=4787) | 21–50 (n=490) | SUPPORTS (n=4102) | REFUTES (n=3977) | tek sayfa (n=5772) | çok sayfa (n=2307) |
|---|---|---|---|---|---|---|---|
| Rastgele | 1.0000 | 0.5766 | 0.3082 | 0.7065 | 0.7078 | 0.6946 | 0.7386 |
| Lead (sayfa sırası) | 1.0000 | 0.8120 | 0.6265 | 0.8428 | 0.8899 | 0.8387 | 0.9341 |
| TF-IDF (1-2 gram, sublinear) | 1.0000 | 0.9584 | 0.8633 | 0.9732 | 0.9608 | 0.9770 | 0.9423 |
| BM25 (k1=0.9, b=0.5) | 1.0000 | 0.9578 | 0.8633 | 0.9727 | 0.9605 | 0.9768 | 0.9415 |
| Bi-encoder (MiniLM + başlık) | 1.0000 | 0.9365 | 0.8755 | 0.9612 | 0.9482 | 0.9770 | 0.8994 |
| Cross-encoder (sıfır atış) | 1.0000 | 0.9584 | 0.9204 | 0.9751 | 0.9658 | 0.9780 | 0.9519 |
| Cross-encoder (ince ayarlı) | 1.0000 | 0.9954 | 0.9878 | 0.9983 | 0.9947 | 0.9969 | 0.9957 |
| Hibrit BM25 + bi-encoder (RRF) | 1.0000 | 0.9699 | 0.9163 | 0.9798 | 0.9744 | 0.9894 | 0.9463 |
| Hibrit BM25 + CE sıfır atış (RRF) | 1.0000 | 0.9724 | 0.9265 | 0.9839 | 0.9744 | 0.9867 | 0.9606 |
| Hibrit BM25 + CE ince ayarlı (RRF) | 1.0000 | 0.9900 | 0.9510 | 0.9924 | 0.9897 | 0.9946 | 0.9822 |

Hit@5 = 0 olan çift sayısı: Rastgele: 2366; Lead (sayfa sırası): 1083; TF-IDF (1-2 gram, sublinear): 266; BM25 (k1=0.9, b=0.5): 269; Bi-encoder (MiniLM + başlık): 365; Cross-encoder (sıfır atış): 238; Cross-encoder (ince ayarlı): 28; Hibrit BM25 + bi-encoder (RRF): 185; Hibrit BM25 + CE sıfır atış (RRF): 168; Hibrit BM25 + CE ince ayarlı (RRF): 72.

## 4. Eşleştirilmiş bootstrap karşılaştırmaları (1000 örneklem)

| A | B | Ölçüt | A − B | p |
|---|---|---|---|---|
| Cross-encoder (ince ayarlı) | BM25 (k1=0.9, b=0.5) | hit@5 | +0.0298 | 0.0 |
| Cross-encoder (ince ayarlı) | BM25 (k1=0.9, b=0.5) | mrr | +0.1190 | 0.0 |
| Cross-encoder (ince ayarlı) | Cross-encoder (sıfır atış) | hit@5 | +0.0260 | 0.0 |
| Cross-encoder (ince ayarlı) | Cross-encoder (sıfır atış) | mrr | +0.1211 | 0.0 |
| Cross-encoder (ince ayarlı) | Lead (sayfa sırası) | hit@5 | +0.1306 | 0.0 |
| Cross-encoder (ince ayarlı) | Lead (sayfa sırası) | mrr | +0.2539 | 0.0 |
| Cross-encoder (sıfır atış) | BM25 (k1=0.9, b=0.5) | hit@5 | +0.0038 | 0.074 |
| Cross-encoder (sıfır atış) | BM25 (k1=0.9, b=0.5) | mrr | -0.0021 | 0.497 |
| BM25 (k1=0.9, b=0.5) | TF-IDF (1-2 gram, sublinear) | hit@5 | -0.0004 | 0.813 |
| BM25 (k1=0.9, b=0.5) | TF-IDF (1-2 gram, sublinear) | mrr | +0.0050 | 0.022 |
| Hibrit BM25 + CE ince ayarlı (RRF) | Cross-encoder (ince ayarlı) | hit@5 | -0.0054 | 0.0 |
| Hibrit BM25 + CE ince ayarlı (RRF) | Cross-encoder (ince ayarlı) | mrr | -0.0438 | 0.0 |
| Hibrit BM25 + bi-encoder (RRF) | BM25 (k1=0.9, b=0.5) | hit@5 | +0.0104 | 0.0 |
| Hibrit BM25 + bi-encoder (RRF) | BM25 (k1=0.9, b=0.5) | mrr | +0.0097 | 0.0 |
