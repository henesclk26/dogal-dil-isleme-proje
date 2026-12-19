# Sıfır Atış Sinirsel Yöntemler Doğrulama Sonuçları (`paper_dev`)

**Donanım:** CPU (Yerel) (PyTorch 2.15.0+cpu) · **Çift Sayısı:** 8079

## 1. Genel Sonuçlar (Tüm Çiftler - 8.079 Çift)

| Yöntem | Hugging Face Model Kimliği | Süre (s) | Hit@5 [%95 GA] | Frac-Recall@5 | Recall@1 | MRR |
|---|---|---|---|---|---|---|
| **Bi-Encoder (all-MiniLM-L6-v2)** | `sentence-transformers/all-MiniLM-L6-v2` | 1168.66 | 0.9464 [0.9416, 0.9512] | 0.9134 | 0.6293 | 0.7624 |
| **Bi-Encoder (multi-qa-MiniLM-L6-cos-v1)** | `sentence-transformers/multi-qa-MiniLM-L6-cos-v1` | 601.19 | 0.9400 [0.9353, 0.9448] | 0.9065 | 0.6064 | 0.7455 |
| **Bi-Encoder (all-MiniLM-L6-v2) + Başlık Ön Eki** | `sentence-transformers/all-MiniLM-L6-v2` | 684.16 | 0.9548 [0.9505, 0.9593] | 0.9239 | 0.6860 | 0.7993 |
| **Cross-Encoder (ms-marco-MiniLM) [N=2000 Alt Küme]** | `cross-encoder/ms-marco-MiniLM-L-6-v2` | 237.99 | 0.9720 [0.9645, 0.9785] | 0.9417 | 0.7530 | 0.8468 |
| **Hibrit (BM25 + Bi-Encoder RRF)** | `-` | <1 | 0.9771 [0.9738, 0.9803] | 0.9487 | 0.7563 | 0.8519 |
| **Hibrit (BM25 + Cross-Encoder RRF) [N=2000 Alt Küme]** | `-` | <1 | 0.9845 [0.9795, 0.9900] | 0.9550 | 0.7610 | 0.8591 |

## 2. Zorlu Alt Küme Sonuçları (> 5 Tümceli Çiftler)

| Yöntem | Hit@5 [%95 GA] | Frac-Recall@5 | Recall@1 | MRR |
|---|---|---|---|---|
| **Bi-Encoder (all-MiniLM-L6-v2)** | 0.9179 [0.9106, 0.9253] | 0.8675 | 0.5744 | 0.7163 |
| **Bi-Encoder (multi-qa-MiniLM-L6-cos-v1)** | 0.9081 [0.9009, 0.9153] | 0.8568 | 0.5514 | 0.6975 |
| **Bi-Encoder (all-MiniLM-L6-v2) + Başlık Ön Eki** | 0.9308 [0.9240, 0.9375] | 0.8835 | 0.6458 | 0.7667 |
| **Cross-Encoder (ms-marco-MiniLM) [N=2000 Alt Küme]** | 0.9567 [0.9450, 0.9675] | 0.9098 | 0.7260 | 0.8229 |
| **Hibrit (BM25 + Bi-Encoder RRF)** | 0.9649 [0.9596, 0.9695] | 0.9214 | 0.7319 | 0.8312 |
| **Hibrit (BM25 + Cross-Encoder RRF) [N=2000 Alt Küme]** | 0.9760 [0.9675, 0.9837] | 0.9303 | 0.7384 | 0.8406 |

## 3. Bulgular ve Karşılaştırma
- **Bi-Encoder vs. Cross-Encoder:** Cross-Encoder, iddia ve tümceyi ortak dikkat (cross-attention) katmanında işlediği için sözcüksel uyumsuzlukları ve anlamsal ilişkileri daha güçlü yakalamıştır.
- **Hibrit (RRF) Kazancı:** BM25'in tam eşleşme gücü ile sinirsel modelin anlamsal kavrayışı birleştiğinde en dengeli sonuçlar elde edilmiştir.
- **Çalışma Süresi:** Modeller CPU (Yerel) üzerinde verimli şekilde çalıştırılmış, süreler tabloya işlenmiştir.
