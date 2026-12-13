"""
Soylenti ve olagan disi hareket yanitlari (Adim 6a)

Her yanit, konusuna (anlasma ile ilgili mi) ve icerigine gore siniflandirilir;
sonra fiyat tepkisi ve sonraki 180 gunde anlasma bildirimi gelip gelmedigi olculur.
Getiriler analyze.py ile ayni: XU100'e gore fazla getiri, aylik taban duzeltmeli.
"""
import re
import numpy as np
import pandas as pd
from analyze import clustered_t, load

DEAL = re.compile(r"satın al|satış|birleşme|devral|devir|ortaklık|ortak girişim|yatırım yapaca|hisse(?:ler)?(?:in)? (?:satış|devr|alım)|"
                  r"pay(?:ların)? (?:satış|devr|alım)|görüşme|müzakere|teklif|ihale|anlaşma|stratejik ortak|potansiyel alıcı|sermaye artırım")
CONFIRM = re.compile(r"görüşmeler(?:imiz)? (?:devam|sürmekte|başla|yapıl|olumlu)|görüşmelere başlan|müzakereler(?:imiz)? (?:devam|sürmekte)|"
                     r"değerlendirme(?:ler)?(?:imiz)? (?:devam|sürmekte|aşamasında)|değerlendirilmektedir|çalışmalar(?:ımız)? (?:devam|sürmekte)|"
                     r"teklif (?:verilmi|sunulmu|alınmı|iletilmi)|niyet mektubu imzala|mutabakat zaptı imzala|gizlilik anlaşması imzala|haber(?:ler)?(?:i)? doğru|(?<!değil)doğrudur|"
                     r"incelenmektedir|ön görüşme")
DENY = re.compile(r"gerçeği yansıtma|doğru değil|asılsız|gerçek dışı|gerçekdışı|herhangi bir (?:görüşme|müzakere|çalışma|anlaşma|teklif|girişim|temas)"
                  r"[^.]{0,60}?(?:bulunmamakta|yoktur|yapılmamakta|söz konusu değil|olmamıştır)|söz konusu değildir|bilgimiz (?:bulunmamakta|yoktur)|"
                  r"spekülatif|yanlış")
NODEC = re.compile(r"(?:alınmış|verilmiş|kesinleşmiş)[^.]{0,30}?(?:karar|durum)[^.]{0,20}?(?:bulunmamakta|yoktur)|henüz (?:bir )?karar")
NONE_UNDISCLOSED = re.compile(r"(?:kamuya )?açıklanmamış[^.]{0,60}?(?:özel durum|bilgi|husus)[^.]{0,40}?(?:bulunmamakta|yoktur|olmadığı)|"
                              r"özel durum açıklaması yapılmasını gerektiren[^.]{0,80}?(?:bulunmamakta|yoktur)")


def classify(row):
    b = row["b"]
    deal = bool(DEAL.search(b))
    if row["kaynak"] == "olagan_disi":
        # Bu yanitlarin tamami fiilen "aciklanmamis ozel durum yok" diyor (farkli kaliplarla);
        # bir sureci dogrulayan yanit ayrica isaretlenir.
        if CONFIRM.search(b):
            return deal, "dogruluyor"
        return False, "aciklanmamis_bilgi_yok"
    if CONFIRM.search(b):
        return deal, "dogruluyor"
    if DENY.search(b):
        return deal, "yalanliyor"
    if NODEC.search(b):
        return deal, "karar_yok"
    return deal, "diger"


def main():
    r = pd.read_pickle("cikti_zincir/rumor_raw.pkl")
    cls = r.apply(classify, axis=1, result_type="expand")
    r["anlasma_konulu"], r["yanit"] = cls[0], cls[1]

    u = load()
    u["kap_id"] = u["kap_id"].astype(str)
    r = r.merge(u[["kap_id", "pre20", "pre5", "d0_2", "post3_20", "event_day", "abn_log_volume_0_2"]], on="kap_id", how="left")

    # 180 gun icinde ayni hissede anlasma bildirimi (imza / onay / tamamlanma)
    st = pd.read_csv("cikti_zincir/event_stage.csv", dtype={"kap_id": str})
    ev = pd.read_csv("cikti_tum/events.csv", usecols=["kap_id", "ticker", "published_at"], dtype={"kap_id": str}, parse_dates=["published_at"])
    deals = ev.merge(st[st["stage"].isin(["imza", "onaylandi", "tamamlandi"])], on="kap_id")
    end = ev["published_at"].max()
    def followed(x):
        if (end - x.published_at).days < 180:
            return np.nan
        d = deals[(deals.ticker == x.ticker) & (deals.published_at > x.published_at) & (deals.published_at <= x.published_at + pd.Timedelta(days=180))]
        return float(len(d) > 0)
    r["anlasma_180g"] = r.apply(followed, axis=1)
    r.drop(columns=["b"]).to_csv("cikti_zincir/rumor_classified.csv", index=False, encoding="utf-8-sig")

    rows = []
    for (k, y, dl), x in r.groupby(["kaynak", "yanit", "anlasma_konulu"]):
        rec = {"kaynak": k, "yanit": y, "anlasma_konulu": dl, "n": len(x), "n_fiyat": int(x["d0_2"].notna().sum()),
               "anlasma_180g_pct": 100 * x["anlasma_180g"].mean()}
        for c in ["pre20", "pre5", "d0_2", "post3_20"]:
            z = x.dropna(subset=[c])
            rec[c + "_pct"] = 100 * z[c].mean() if len(z) else np.nan
            rec[c + "_med_pct"] = 100 * z[c].median() if len(z) else np.nan
            rec[c + "_t"] = clustered_t(z[c], z["event_day"]) if len(z) >= 10 else np.nan
        rec["hacim_med"] = x["abn_log_volume_0_2"].median()
        rows.append(rec)
    s = pd.DataFrame(rows)
    s.to_csv("cikti_zincir/rumor_summary.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    print(r.groupby(["kaynak", "anlasma_konulu", "yanit"]).size())
    print(s[["kaynak", "yanit", "anlasma_konulu", "n", "n_fiyat", "anlasma_180g_pct", "pre20_pct", "pre20_t", "pre5_pct", "d0_2_pct", "d0_2_t", "post3_20_pct", "post3_20_t", "hacim_med"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
