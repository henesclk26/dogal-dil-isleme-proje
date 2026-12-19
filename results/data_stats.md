# FEVER Kanıt Tümcesi Veri Kümesi İstatistikleri

Bu rapor, `src/prepare.py` tarafından üretilen değerlendirme çiftlerine ait betimsel istatistikleri içerir.

## 1. İddia ve Çift Dağılımı

| Bölüm (Split) | Toplam İddia | SUPPORTS | REFUTES | NOT ENOUGH INFO (Elenen) | Üretilen Çift (Pairs) |
|---|---|---|---|---|---|
| **train** | 145449 | 80035 | 29775 | 35639 | 140085 |
| **paper_dev** | 9999 | 3333 | 3333 | 3333 | 8079 |
| **paper_test** | 9999 | 3333 | 3333 | 3333 | 7937 |

## 2. Çift Düzeyinde Metrikler ve Dağılımlar

| Bölüm | Çok Sayfalı İddia Oranı (%) | Sayfa Başına Tümce (Ort ± Std) | Sayfa Başına Tümce (Medyan [Min, Maks]) | Çift Başına Gold Sayısı (Ort) | ≤ 5 Tümceli Çift Oranı (%) |
|---|---|---|---|---|---|
| **train** | %34.72 | 11.6 ± 7.4 | 10 [1, 68] | 1.46 | %24.33 |
| **paper_dev** | %28.56 | 9.4 ± 6.8 | 8 [1, 47] | 1.38 | %34.68 |
| **paper_test** | %26.69 | 10.3 ± 6.7 | 9 [1, 45] | 1.40 | %28.95 |

## 3. Önemli Notlar ve Sınırlılıklar
- **NOT ENOUGH INFO Elenmesi:** Kanıt içermeyen NEI iddiaları sayfa içi tümce sıralama görevine doğrudan kanıt sağlamadığı için değerlendirme kapsamı dışında bırakılmıştır.
- **≤ 5 Tümceli Sayfalar:** Bu çiftlerde Hit@5 başarı ölçütü doğal olarak %100'e yaklaşmaktadır; bu nedenle modeller değerlendirilirken hem tüm küme hem de >5 tümceli alt küme ayrı ayrı raporlanacaktır.
- **Unicode Eşleşmesi:** Wikipedia başlıklarında NFC normalizasyonu sayesinde tüm başlıklar kayıpsız eşleştirilmiştir.
