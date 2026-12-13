# events.csv kolon sözlüğü

Her satır bir KAP bildirimi. Ham KAP dosyası ile GPT çıktısı `kap_id` üzerinden birleştirildi.

## Kimlik ve zaman
| Kolon | Açıklama | Kaynak |
|---|---|---|
| kap_id, kap_url | KAP bildirim numarası ve linki | ham |
| ticker, company | Hisse kodu ve şirket unvanı | ham (başlık) |
| published_at | KAP'ta yayın tarihi ve saati | ham (başlık) |
| weekday | Yayın günü | hesaplanan |
| session_flag | seans_oncesi (<09:30), seans_ici (09:30–18:00), seans_sonrasi (≥18:00). Yaklaşık; kesin işlem günü fiyat takvimiyle atanacak | hesaplanan |
| first_signature_at, last_signature_at | Bildirimin imzalandığı ilk ve son zaman | ham (metin) |

## KAP'ın kendi bilgisi (GPT'siz, deterministik)
| Kolon | Açıklama |
|---|---|
| disclosure_type | KAP bildirim tipi (ör. "Özel Durum Açıklaması (Genel)", "Pay Alım Satım Bildirimi") |
| subject | "Özet Bilgi" satırı, yani bildirimin konusu |
| format_version | v1_pipe: eski tablolu form; v2_flat: düz metin |
| is_update / is_correction / is_delayed | Formdaki Güncelleme mi / Düzeltme mi / Ertelenmiş açıklama mı alanları. Boş = formda bu alan yok |
| prev_ref_dates, n_prev_ref_dates | "Konuya ilişkin daha önce yapılan açıklamanın tarihi" alanındaki tarihler. Anlaşma zincirlerini kurmak için kullanılacak |
| related_companies | Formdaki ilgili şirketler |
| attachment_count, attachments_ocr, attachments_skipped | Ek sayısı; OCR'dan geçen ve okunamayan ekler |
| dedup_group, is_first_in_group | Aynı hisse + aynı tip + aynı konu, 3 saat içinde → aynı olay. Analizde sadece is_first_in_group = True satırlar kullanılır |

## GPT çıktısından
| Kolon | Açıklama |
|---|---|
| event_type_gpt | GPT'nin yazdığı ham olay türü (serbest metin) |
| event_type | Kanonik olay türü (farklı yazımlar birleştirildi, `EVENT_TYPE_MAP`) |
| is_deal_type | Anlaşma takibine girecek türler (birleşme/satın alma, varlık alım-satımı, pay devri, sözleşme, ihale, iptal, onay) |
| sentiment, sentiment_score, confidence_score, is_low_signal | GPT'nin yorumu. Backtest'te dikkatli kullanılmalı (look-ahead riski) |
| primary_label, primary_value, primary_amount, primary_unit, primary_currency | GPT'nin "en önemli" dediği alan |
| primary_in_main_text | Bu tutar bildirim metninde geçiyor mu (milyon/milyar dahil) |
| primary_in_any_text | Metinde ya da ek özetlerinde geçiyor mu. False = GPT hesaplamış (ör. adet × fiyat) veya hata; kontrol edilmeli |
| counterparty, status | GPT'nin "Karşı taraf" ve "Durum" alanları |
| n_extracted_fields | GPT'nin çıkardığı alan sayısı. Tüm alanlar event_fields.csv'de |

# event_fields.csv
GPT'nin çıkardığı tüm alanlar, uzun formatta: kap_id, label, value, amount, amount_raw (aralık/değişim ise), unit, currency, is_primary.

# problems.csv
Eşleşmeyen kap_id'ler ve başlığı ayrıştırılamayan bildirimler. 2016'da boş.

# event_returns.csv (Adım 3)
Her haber için fiyat tepkisi. `kap_id` ile events.csv'ye bağlanır. Getiriler oran olarak (0,01 = %1).

| Kolon | Açıklama |
|---|---|
| event_day | Fiyatın habere tepki verebileceği ilk işlem günü. 18:00'den önce yayınlanan haber aynı gün; 18:00 ve sonrası, hafta sonu ya da tatil → sonraki işlem günü |
| beta | Hissenin XU100'e duyarlılığı. Haberden önceki [-260, -21] işlem gününden tahmin edilir |
| alpha | Kayıt için tutulur, hesapta kullanılmaz (yüksek enflasyon nedeniyle yapay olarak yüksek çıkıyor) |
| model | market_model: beta tahmin edildi; market_adjusted: yeterli veri yok, beta = 1 |
| car_m20_m1 | Haberden önceki 20 işlem gününde endekse göre fazla getiri (fiyatlanma / sızıntı) |
| car_m5_m1 | Haberden önceki 5 işlem günü |
| ar_0 | Haber günü |
| car_0_1, car_0_2 | Haber günü + sonraki 1 / 2 gün (ilk tepki) |
| car_p3_p20 | 3. günden 20. güne (tepki devam ediyor mu, geri mi dönüyor) |
| raw_ret_0_2, mkt_ret_0_2 | Hissenin ve XU100'ün düzeltilmemiş getirisi, [0, +2] |
| abn_log_volume_0_2 | Haber günleri hacminin normal hacme göre log farkı (0,7 ≈ 2 kat hacim) |
| n_other_events_m20_p20 | Aynı hissede pencere içindeki diğer haber sayısı. Çoksa tepki karışır |
| window_complete, window_has_suspect, n_missing_days | Pencere kalitesi |
| usable | Analize uygun: fiyat var, pencere tam, şüpheli gün yok |

Not: Veri sağlayıcıda neredeyse hiç hisse verisi olmayan 13 gün (ör. 05–12.03.2025) takvimden çıkarıldı; liste removed_gap_days.csv'de.
