# Hata Analizi (`paper_test`, yöntem: `ce_finetuned`)

- Hit@5 = 0 olan çift sayısı: **50 / 7937** (0.63%)
- İncelenen örnek: 50 (tohum 42) → `results/error_analysis_paper_test.csv`
- `bm25` bulup `ce_finetuned` kaçırdı: 19 çift; tersi: 300 çift → `results/error_contrast_paper_test.csv`

## Hataların nesnel özellikleri (tüm hatalar, tüm küme ile karşılaştırma)

| Özellik | Hatalarda oran | Tüm kümede oran |
|---|---|---|
| Sayfa >20 tümce | 22.00% | 8.03% |
| Sayfa ≤5 tümce | 0.00% | 28.95% |
| Etiket REFUTES | 64.00% | 49.70% |
| Çok sayfalı kanıt | 42.00% | 26.69% |
| İddiada rakam var | 10.00% | 21.77% |

İncelenen örneklerde gold tümcenin en iyi sırası: medyan 7, en küçük 6, en büyük 17.

## Sezgisel kategori ÖNERİLERİ (otomatik, insan etiketi değildir)

Bir örnek birden çok öneri alabilir. Nihai kategoriler CSV'deki `kategori` sütununa elle girilmelidir.

| Öneri | Örnek sayısı |
|---|---|
| 4-olumsuzlama/çelişki | 32 |
| 2-parafraz/sözcük uyumsuzluğu | 32 |
| 5-çok adımlı/başka sayfa | 21 |
| 1-eş-gönderim/zamir | 11 |
| 6-eksik gold notu? | 10 |
| 3-sayı/tarih | 5 |
| 7-diğer | 2 |

## Kategori etiketlemesi (50 örnek, tek birincil kategori)

Her satıra `results/error_analysis_paper_test.csv` dosyasındaki `kategori` sütununda tek bir birincil hata kategorisi atanmıştır (toplam 50 örnek):

| Kategori | Örnek sayısı | Oran |
|---|---:|---:|
| eksik gold | 17 | 34.0% |
| çok adımlı | 12 | 24.0% |
| çelişki | 10 | 20.0% |
| parafraz | 5 | 10.0% |
| zamir | 4 | 8.0% |
| diğer | 2 | 4.0% |
| **Toplam** | **50** | **100.0%** |

### Kategorilere göre somut örnekler

- **eksik gold (17 / %34.0):**
  - `14800_Benjamin_Franklin` (SUPPORTS): İddia *"Benjamin Franklin was a spokesman."* — Modelin 1. tahmini (*"...initially as an author and spokesman in London for several colonies."*) iddiayı kelimesi kelimesine desteklerken, gold tümce (id 1) `spokesman` sözcüğünü dahi içermemektedir.
  - `142729_Arijit_Singh` (SUPPORTS): İddia *"Arjit Singh is male."* — Modelin ilk 3 tahmini (*"He won Filmfare Award for Best Male Playback Singer..."*) iddiayı doğrudan desteklediği hâlde gold kümesine dahil edilmemiştir.
- **çok adımlı (12 / %24.0):**
  - `86289_Twitter` (REFUTES): İddia *"Joseph Merrick's was the subject of thousands of hate tweets."* — Gold tümce Twitter'ın 2006'da kurulduğunu söyler; Joseph Merrick'in 1890'da öldüğü bilgisi başka sayfada olduğu için bu sayfada tek başına iddiayla bağlantısız görünmektedir.
  - `116860_Cold_War` (SUPPORTS): İddia *"Burbank, California is a location where secret and technologically advanced airplanes were produced during the cold war."* — Uçakların Ekim 1962'de üretildiği bilgisi `Burbank,_California` sayfasındadır; `Cold_War` sayfasındaki gold tümce yalnızca 1947–1991 tarih aralığını verir.
- **çelişki (10 / %20.0):**
  - `79800_Firefox` (REFUTES): İddia *"Firefox is a desktop-only browser."* — Model "desktop browser" geçen tümceleri öne alırken, Android/iOS sürümlerini anlatarak iddiayı dolaylı çürüten gold tümceler 7. sırada kalmıştır.
  - `118200_Syco` (REFUTES): İddia *"Syco is a streaming service."* — Gold tümce şirketin gerçek faaliyet alanlarını sayarak dolaylı çürütür; model genel tanım tümcesini 1. sıraya koymuştur.
- **parafraz (5 / %10.0):**
  - `70005_IMDb` (SUPPORTS): İddia *"IMDb is crowdsourced."* — Gold tümce kavramı farklı sözcüklerle açar (*"The site enables registered users to submit new material and edits to existing entries."*).
  - `5093_Richard_Kuklinski` (SUPPORTS): İddia *"Richard Kuklinski led other lives."* — Gold tümcede *"double life"* ifadesi kullanılır; model iddia sözcüğü *"led"* ile örtüşen başka bir tümceyi öne çıkarmıştır.
- **zamir (4 / %8.0):**
  - `222738_Vedic_Sanskrit` (REFUTES): İddia *"Vedic Sanskrit is an ancient writing system."* — Gold tümce *"It was orally preserved..."* zamiriyle başlayıp özneyi ve yazı sistemi sözcüğünü anmadan dolaylı çürütür.
  - `55025_The_Weeknd` (REFUTES): İddia *"House of Balloons is by a woman singer."* — Gold tümce (*"This allowed him to release of his debut mixtape, House of Balloons..."*) cinsiyet çürütmesini yalnızca *him/his* zamirleri üzerinden verir.
- **diğer (2 / %4.0):**
  - `137813_George_III_of_the_United_Kingdom` (REFUTES): İddia *"George III was killed by his son."* — Gold tümce kralın ölümünden değil akıl hastalığının belirsiz nedeninden (porfiri) söz etmektedir; tartışmalı/gürültülü bir gold eşleşmesidir.
  - `103050_General_Motors` (REFUTES): İddia *"General Motors had non-automotive factories."* — Modelin 1. tahmini GM'nin otomotiv dışı markaları olduğunu doğrudan söylerken, gold olarak yalnızca genel giriş tümcesi işaretlenmiştir.

## Örnekler (ilk 6 örnek, otomatik seçim)

**64660_Charles_de_Gaulle** (REFUTES, 30 tümce, gold en iyi sıra: 14)
- İddia: Charles de Gaulle was used as the basis of a French political stance.
- Gold: Charles André Joseph Marie de Gaulle ( [ ʃaʁl də ɡol ] ; 22 November 1890 -- 9 November 1970 ) was a French general and statesman .
- Model 1. tahmin: In the context of the Cold War , de Gaulle initiated his `` Politics of Grandeur '' , asserting that France as a major power should not rely on other countries , such as the US , for its national security and prosperity .
- Öneri: 4-olumsuzlama/çelişki

**222738_Vedic_Sanskrit** (REFUTES, 9 tümce, gold en iyi sıra: 8)
- İddia: Vedic Sanskrit is an ancient writing system.
- Gold: It was orally preserved , predating the advent of Brahmi script by several centuries .
- Model 1. tahmin: It is the ancient language of the Vedas of Hinduism , texts compiled over the period of the mid-2nd to mid-1st millennium BCE .
- Öneri: 1-eş-gönderim/zamir; 2-parafraz/sözcük uyumsuzluğu; 4-olumsuzlama/çelişki

**86289_Twitter** (REFUTES, 10 tümce, gold en iyi sıra: 9)
- İddia: Joseph Merrick's was the subject of thousands of hate tweets.
- Gold: Twitter was created in March 2006 by Jack Dorsey , Noah Glass , Biz Stone , and Evan Williams and launched in July .
- Model 1. tahmin: Twitter ( [ ˈtwɪtər ] ) is an online news and social networking service where users post and interact with messages , `` tweets '' , restricted to 140 characters .
- Öneri: 2-parafraz/sözcük uyumsuzluğu; 4-olumsuzlama/çelişki; 5-çok adımlı/başka sayfa

**165705_Kara_DioGuardi** (SUPPORTS, 9 tümce, gold en iyi sıra: 7)
- İddia: American Idol (season 8) had at least one female judge.
- Gold: She writes music primarily in the pop rock genre .
- Model 1. tahmin: Kara Elizabeth DioGuardi ( [ ˈkærə_diːoʊ-ˈɡwɑːrdi ] born December 9 , 1970 ) is an American singer-songwriter , record producer , music publisher , A&R executive , composer and TV personality .
- Öneri: 1-eş-gönderim/zamir; 2-parafraz/sözcük uyumsuzluğu; 3-sayı/tarih; 5-çok adımlı/başka sayfa

**79800_Firefox** (REFUTES, 13 tümce, gold en iyi sıra: 7)
- İddia: Firefox is a desktop-only browser.
- Gold: Firefox is available for Windows , macOS and Linux operating systems , with its Firefox for Android available for Android ( formerly Firefox for mobile , it also ran on the discontinued Firefox OS ) ; where all of these versions use the Gecko layout engine to render web pages , which implements current and anticipated web standards . || An additional version , Firefox for iOS , was released in late 2015 , but this version does not use Gecko due to Apple 's restrictions limiting third-party web browsers to the WebKit-based layout engine built into iOS .
- Model 1. tahmin: Mozilla Firefox ( or simply Firefox ) is a free and open-source web browser developed by the Mozilla Foundation and its subsidiary the Mozilla Corporation .
- Öneri: 4-olumsuzlama/çelişki

**118200_Syco** (REFUTES, 15 tümce, gold en iyi sıra: 6)
- İddia: Syco is a streaming service.
- Gold: The company operates a record label , talent agency , film , music , and television production company , as well as a music publishing house .
- Model 1. tahmin: Syco Entertainment , often known simply as Syco , is a British entertainment company established by British entertainment mogul Simon Cowell .
- Öneri: 2-parafraz/sözcük uyumsuzluğu; 4-olumsuzlama/çelişki

