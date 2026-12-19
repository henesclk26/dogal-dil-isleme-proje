# Sıfır Atış Sinirsel Yöntemler Doğrulama Sonuçları (`paper_dev`)

**Donanım:** NVIDIA GeForce RTX 4060 Laptop GPU (PyTorch 2.15.0+cu132) · **Çift Sayısı:** 8079

## 1. Genel Sonuçlar (Tüm Çiftler - 8.079 Çift)

| Yöntem | Hugging Face Model Kimliği | Süre (s) | Hit@5 [%95 GA] | Frac-Recall@5 | Recall@1 | MRR |
|---|---|---|---|---|---|---|
| **Bi-Encoder (all-MiniLM-L6-v2)** | `sentence-transformers/all-MiniLM-L6-v2` | 21.91 | 0.9464 [0.9416, 0.9512] | 0.9134 | 0.6293 | 0.7624 |
| **Bi-Encoder (multi-qa-MiniLM-L6-cos-v1)** | `sentence-transformers/multi-qa-MiniLM-L6-cos-v1` | 20.33 | 0.9400 [0.9353, 0.9448] | 0.9065 | 0.6064 | 0.7455 |
| **Bi-Encoder (all-MiniLM-L6-v2) + Başlık Ön Eki** | `sentence-transformers/all-MiniLM-L6-v2` | 23.42 | 0.9548 [0.9505, 0.9593] | 0.9239 | 0.6860 | 0.7993 |
| **Cross-Encoder (ms-marco-MiniLM)** | `cross-encoder/ms-marco-MiniLM-L-6-v2` | 26.01 | 0.9705 [0.9668, 0.9741] | 0.9408 | 0.7433 | 0.8401 |
| **Hibrit (BM25 + Bi-Encoder RRF)** | `-` | <1 | 0.9771 [0.9738, 0.9803] | 0.9487 | 0.7563 | 0.8519 |
| **Hibrit (BM25 + Cross-Encoder RRF)** | `-` | <1 | 0.9792 [0.9760, 0.9822] | 0.9495 | 0.7461 | 0.8481 |

## 2. Zorlu Alt Küme Sonuçları (> 5 Tümceli Çiftler)

| Yöntem | Hit@5 [%95 GA] | Frac-Recall@5 | Recall@1 | MRR |
|---|---|---|---|---|
| **Bi-Encoder (all-MiniLM-L6-v2)** | 0.9179 [0.9106, 0.9253] | 0.8675 | 0.5744 | 0.7163 |
| **Bi-Encoder (multi-qa-MiniLM-L6-cos-v1)** | 0.9081 [0.9009, 0.9153] | 0.8568 | 0.5514 | 0.6975 |
| **Bi-Encoder (all-MiniLM-L6-v2) + Başlık Ön Eki** | 0.9308 [0.9240, 0.9375] | 0.8835 | 0.6458 | 0.7667 |
| **Cross-Encoder (ms-marco-MiniLM)** | 0.9549 [0.9494, 0.9606] | 0.9094 | 0.7097 | 0.8116 |
| **Hibrit (BM25 + Bi-Encoder RRF)** | 0.9649 [0.9596, 0.9695] | 0.9214 | 0.7319 | 0.8312 |
| **Hibrit (BM25 + Cross-Encoder RRF)** | 0.9682 [0.9632, 0.9727] | 0.9228 | 0.7144 | 0.8227 |

## 3. Bulgular ve Karşılaştırma
- **Bi-Encoder vs. Cross-Encoder:** Cross-Encoder, iddia ve tümceyi ortak dikkat (cross-attention) katmanında işlediği için sözcüksel uyumsuzlukları ve anlamsal ilişkileri daha güçlü yakalamıştır.
- **Hibrit (RRF) Kazancı:** BM25'in tam eşleşme gücü ile sinirsel modelin anlamsal kavrayışı birleştiğinde en dengeli sonuçlar elde edilmiştir.
- **Çalışma Süresi:** Modeller NVIDIA GeForce RTX 4060 Laptop GPU üzerinde verimli şekilde çalıştırılmış, süreler tabloya işlenmiştir.
