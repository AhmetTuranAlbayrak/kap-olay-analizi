# KAP olay analizi: Borsa İstanbul'da bildirimlerin fiyat etkisi ve olay zincirleri

> **English summary.** Event study of ~62,700 Public Disclosure Platform (KAP) filings for 244 Borsa İstanbul stocks (Aug 2016 – Aug 2026), joined with daily and intraday prices. It measures how much and *when* prices react to each disclosure type (before the filing, at the open, during the session, in the following days), and links related filings into event chains — deals (negotiation → approval → completion) and capital-increase processes (board decision → regulator approval → rights trading) — to measure completion rates and pre-announcement drift. All rules are built on 2016–22 and tested on 2023–26. Raw data is not included.

## Sorular

1. **Ne kadar?** Her bildirim türüne fiyat ne kadar tepki veriyor (piyasaya göre fazla getiri)?
2. **Ne zaman?** Tepkinin ne kadarı bildirimden önce, ne kadarı açılışta, seans içinde ve sonraki günlerde gerçekleşiyor?
3. **Olay zincirleri:** Aynı anlaşmaya ya da sermaye artırımına ait ardışık bildirimler birbirine bağlanınca süreçlerin ne kadarı tamamlanıyor, ne kadar sürüyor ve fiyat sürecin hangi aşamasında hareket ediyor?

## Öne çıkan bulgular

Ayrıntılar için bkz. [BULGULAR.md](BULGULAR.md).

- **Pay geri alımı:** Bildirim günü +%0,46 (t 4,3). Önceki 20 günde −%1,41, sonrasında +%0,71.
- **Yeni sözleşme:** +%0,52 (t 4,1). Seans içinde gelen bildirimde kazanç sonraki 2 günde geri veriliyor.
- **Finansal sonuçlar:** −%0,74 (t −5,1).
- **Zamanlama:** GPT'nin "çok olumlu" dediği bildirimlerde toplam hareketin yaklaşık %79'u bildirimden önce gerçekleşmiş. "Olumsuz" bildirimlerde düşüş açılıştan sonra da sürüyor.
- **Anlaşma zincirleri:** 7.714 bildirim 4.230 zincire bağlandı. Başlangıcı belirsiz olan ve sonucu belli 664 anlaşmanın %28'i tamamlandı, kalanların çoğunda sonuç hiç açıklanmadı.
- **Büyük anlaşmalar** (piyasa değerinin %20'si ve üstü): Duyurudan 20 gün önceden 2 gün sonrasına kadar +%4,4 (t 3,2, n=123).
- **Sermaye artırımı süreçleri** (201): Bedelsizin %70'i onaylandı, onaya ortanca 60 gün. %300 ve üstü bedelsizde duyuru öncesi pencerede +%12,2 (t 4,5); bedelli ilk ilan günü −%4,7 (t −4,1). SPK onay ilanı fiyatı oynatmıyor.
- **Zaman testi:** Büyük oranlı bedelsiz ve bedelli sonuçları 2023–26'da da tuttu. Anlaşmaların genel duyuru öncesi avantajı ise test döneminde kayboldu (+%1,8 → +%0,4).

## Yöntem

- **Fazla getiri:** hisse − β·XU100. β, [−260, −21] günlük pencereden tahmin edildi; aylık taban kayması çıkarıldı. t istatistikleri gün bazında kümelendi, anlamlılık eşiği |t| ≥ 3.
- **Olay günü:** 18:00'den önce gelen bildirim aynı gün, sonra gelen ya da tatile denk gelen bildirim ertesi işlem günü sayıldı. Saatlik veriyle tepki; önce, açılış, seans içi ve sonraki günler olarak parçalandı.
- **Veri temizliği:** Fiyat sağlayıcısındaki 13 toplu boşluk günü takvimden çıkarıldı.
- **Anlaşma zincirleri:** KAP'taki "önceki açıklama tarihi" referansı, aynı karşı taraf ve konu benzerliği kullanılarak bildirimler zincirlendi. Tamamlanmış bir zincire yeni başlangıç bağlanmadı. Her bildirime bir aşama atandı: görüşme, imza, onay, tamamlandı, iptal.
- **Sermaye artırımı süreçleri:** Hisse ve yönetim kurulu karar tarihi bir süreç sayıldı. Hak kullanımı, rüçhan ya da tescil görülen süreç onaylanmış sayıldı. 540 gün içinde yenilenen başvuru aynı süreç kabul edildi. 365 günden uzun ses çıkmayan süreç "sessiz" sayıldı.
- **Büyüklük:** Anlaşma tutarı, piyasa değerine oranlandı. Döviz tutarları FRED aylık kurlarıyla TL'ye çevrildi.
- **Zaman testi:** Bütün kurallar 2016–22 verisiyle kuruldu, 2023–26 verisiyle test edildi.

## Çalıştırma sırası

Bütün komutlar depo kök klasöründen çalıştırılır. Çıktılar `cikti_*` klasörlerine yazılır.

```
# 1. Olay tablosu: ham KAP JSON + GPT skorları -> cikti_tum/events.csv
python build_events.py --raw all_kap_summary_YYYY.json --gpt all_kap_sentiment_YYYY.json --out cikti_tum
# 2. Fiyatlar ve olay başına fazla getiri
python build_prices.py
python build_returns.py
# 3. Bildirim türlerine göre tepki ve zamanlama
python analyze.py
python build_intraday.py ; python build_intraday.py --shift 10 ; python analyze_intraday.py
# 4. Olay zincirleri
python build_chains.py ; python analyze_chains.py   # anlaşmalar
python analyze_capital.py                           # sermaye artırımı süreçleri
python analyze_rumors.py                            # KAP'taki söylenti / olağan dışı hareket yanıtları
python analyze_size.py                              # anlaşma büyüklüğü ve duyuru öncesi hareket
# 5. Zaman testi
python analyze_oos.py
```

`analyze_size.py`, hisse başına pay sayısını `cikti_zincir/shares_final.csv` dosyasından okuyor (kolonlar: ticker, pay_sayisi). Bu dosya İş Yatırım'ın güncel sermaye verisinden, yoksa KAP'taki ödenmiş sermayeden hazırlandı ve depoda yok.

## Veri

Ham veri depoda **yok**:

- **KAP bildirimleri ve GPT skorları:** 2016–2026, 244 şirket, kişisel veri seti. Olay tablosunun yapısı `KOLONLAR.md`'de anlatılıyor.
- **Günlük ve saatlik fiyatlar:** Veri sağlayıcısından alındı, lisans gereği paylaşılmıyor.

Depoda olan tek veri dosyası `veri/kur_aylik.csv` (FRED aylık döviz kurları).

## Kısıtlar

- 2017 KAP verisi eksik. İşlem maliyetleri hesaba katılmadı.
- GPT skorlarının üretildiği modelin bilgi kesim tarihi bilinmiyor; skorlar geleceği "görmüş" olabilir. Bu yüzden zincirler ve sermaye artırımı sinyalleri GPT'siz, KAP'ın kendi alanlarından kuruldu.
- Tamamlanma oranı yalnızca başlangıcı belirsiz anlaşmalardan hesaplandı. Doğrudan "imzalandı" diye duyurulan anlaşmalarda batanlar KAP'a hiç düşmediği için oranı şişirirdi.
- Bazı örneklemler küçük: %300 ve üstü bedelsizde n=40, bedelli de n=41.

## İleride yapılacaklar

- **Basın arşivi:** KAP'a düşmeden önce basında çıkan haber ve söylentileri toplamak. Wayback Machine'den 22 finans sitesinin arşivi taranıp haberler şirketlerle eşleştiriliyor, başlıklar bir LLM ile sınıflandırılacak. Amaç şu soruları cevaplamak: KAP'a hiç düşmeyen söylentiler dahil, söylentilerin gerçek gerçekleşme oranı ne? Söylenti çıkmazsa fiyat ne kadar kaybediyor? Basın, KAP'tan ne kadar önce davranıyor?
- Bu sonuçlarla "söylenti duyduğumda ne kazanırım, ne kaybederim" sorusuna cevap veren bir karar aracı kurmak.

## Yapay zekâ kullanımı

- **Kod ve analiz:** Kodun büyük kısmı, analizler ve belgeler bir yapay zekâ asistanıyla (Anthropic'in Claude modeli) birlikte yazıldı. Projenin sorusu, veri kaynakları, hangi yolların deneneceği ve sonuçların yorumu üzerine kararlar proje sahibine ait. Sonuçlar elle kontrol edildi, ama her satır bağımsız olarak doğrulanmadı.
- **KAP veri setindeki GPT skorları:** Olay tablosundaki duygu skoru ve tür etiketleri hazır veri setinden geliyor ve bir GPT modeli tarafından üretilmiş.

*English: Most of the code, analyses and documentation were written with an AI assistant (Anthropic's Claude), under the author's direction; research questions, data choices and interpretation are the author's. Sentiment/type labels in the KAP dataset were produced by a GPT model.*

## Gereksinimler

Python 3.9+, `pip install -r requirements.txt`.
