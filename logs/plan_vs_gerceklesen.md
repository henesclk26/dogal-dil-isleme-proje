# Planlanan ve Gerçekleşen Çalışmalar

TÜBİTAK 2209-A ve ders raporlama standardına uygun olarak, planlanan hedefler ile gerçekleşen durumlar bu dosyada takip edilir.

| No | Planlanan İş | Gerçekleşen İş | Durum | Notlar / Sapma Gerekçesi |
|---|---|---|---|---|
| 1 | Depo iskeleti ve günlüklerin oluşturulması | Klasör yapısı, günlükler, .gitignore, README ve gereksinimler kuruldu | Tamamlandı | - |
| 2 | FEVER verisi ve Wikipedia sayfalarının indirilmesi | scripts/download_data.py ile train, dev, test ve 109 parça wiki-pages C:\fever_data altına başarıyla indirildi ve açıldı | Tamamlandı | - |
| 3 | Veri hazırlama ve filtreleme (src/prepare.py) | src/prepare.py çalıştırıldı. 14.533 sayfa ayıklandı, pairs_train (140.085), pairs_dev (8.079), pairs_test (7.937) ve results/data_stats.md üretildi | Tamamlandı | - |
| 4 | Değerlendirme altyapısı (src/evaluate.py) | src/evaluate.py ve tests/test_evaluate.py yazıldı; Hit@k, Frac-Recall@k, MRR, kırılımlar, %95 bootstrap GA ve eşleştirilmiş test tamamlandı | Tamamlandı | - |
| 5 | Başlangıç yöntemleri (Random, Lead, TF-IDF, BM25) | Random (5 tohum), Lead, TF-IDF varyantları, BM25 ızgara araması ve başlık ön eki varyantı paper_dev üzerinde çalıştırıldı; results/baselines_dev.md üretildi | Tamamlandı | - |
| 6 | Sıfır atış sinirsel yöntemler (Bi-Encoder, Cross-Encoder, RRF Hibrit) | Önce CPU'da (CE 2.000 çiftlik alt kümede), sonra GPU ile tüm paper_dev'de yeniden çalıştırıldı; results/dense_dev.md | Tamamlandı | Alt küme sonucu iyimserdi (hibrit 0.9845 → tam kümede 0.9792); raporda tam küme kullanıldı |
| 7 | Cross-Encoder ince ayarı (Colab T4 planlandı) | Yerel RTX 4060 ile 6 koşu (öğrenme eğrisi + başlık ön eki ablasyonu); seçilen: prefix_all; results/finetune_dev.md | Tamamlandı | Yerel GPU yeterli olduğu için Colab defteri hazırlanmadı |
| 8 | Nihai test değerlendirmesi ve grafikler | Dondurulmuş liste (results/frozen_methods.json) ile paper_test bir kez çalıştırıldı; tablo ve 4 şekil üretildi | Tamamlandı | Plan dışı ek: train–test sayfa örtüşme analizi |
| 9 | Hata analizi (80 örnek, kategori etiketleme) | Testte yalnızca 50 hata olduğu için 50'sinin tamamı CSV'ye çıkarıldı, `kategori` sütunu dolduruldu, sıklık tablosu ve örnekler rapora eklendi | Tamamlandı | 50 örneğin tamamı tek birincil kategoriyle etiketlendi |
| 10 | Demo arayüzü (Gradio) | app.py hazırlandı ve denendi; ekran görüntüsü docs/demo_ekran.jpg | Tamamlandı | Opsiyonel |
| 11 | Sonuç raporu ve README tamamlama | README güncellendi; TÜBİTAK 2209-A sonuç raporu şablona uygun olarak tamamlandı | Tamamlandı | - |
