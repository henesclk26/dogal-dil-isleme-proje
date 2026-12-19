# Üretken Yapay Zekâ Kullanımı

Ders kuralları ve akademik dürüstlük ilkeleri gereğince, bu projede yararlanılan üretken yapay zekâ asistanları ve kullanım amaçları aşağıda kayıt altına alınmaktadır:

1. Proje planı bir yapay zekâ asistanıyla hazırlandı.
2. Kod yazımında, refaktör işlemlerinde ve deney otomasyonunda Antigravity asistanı kullanıldı.
3. Proje planı ve kodlama asistanı promptu Claude ile hazırlandı.
4. Aşama 7–10 Claude ile yürütüldü:
   - ince ayar betiği (src/train_ce.py)
   - örtüşme analizi (src/overlap_analysis.py), hata analizi (src/error_analysis.py)
   - demo (app.py), yeni birim testleri (tests/test_train_ce.py)
5. Hata analizindeki ilk kategori önerileri sezgisel kurallarla otomatik üretilmiştir; ardından `results/error_analysis_paper_test.csv` dosyasındaki 50 örneğin tekil birincil kategori etiketlemesi ve sıklık tablosunun `results/error_analysis_paper_test.md` ile sonuç raporuna eklenmesi Antigravity (Google DeepMind) yardımıyla tamamlanmıştır.
6. Rapordaki tüm sayılar betiklerin results/ altına yazdığı dosyalardan alınmıştır.
