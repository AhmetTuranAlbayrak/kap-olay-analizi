"""
Anlasma buyuklugu ve "soylentiyle onceden alim" analizi (Adim 6b)

Soru: Fon yoneticisi anlasma soylentisini KAP'tan once duyup alim yaparsa,
  - soylenti dogru cikarsa (anlasma KAP'a duserse) ne kazanir?
  - bu, anlasmanin sirkete gore buyuklugune gore nasil degisir?
  - bu buyuklukteki anlasmalarin gerceklesme orani ne?

Buyukluk = anlasma tutari (TL) / piyasa degeri (ilk duyurudan ~30 gun once).
  Piyasa degeri = duzeltilmis kapanis x guncel pay sayisi (KAP'taki odenmis sermaye,
  sirketin finansal raporlarinda en sik gecen deger; nominal 1 TL varsayimi).
  Doviz tutarlar aylik ortalama kurla TL'ye cevrilir (FRED: CCUSMA02TRM618N, EXUSEU).
Getiriler: analyze.py ile ayni (XU100'e gore fazla getiri, aylik taban duzeltmeli).
"""
import numpy as np
import pandas as pd

from analyze import clustered_t, load

AMOUNT_LABELS = ("sözleşme tutarı", "işlem tutarı", "toplam tutar", "toplam işlem tutarı", "satış bedeli",
                 "satış tutarı", "alış bedeli", "satın alma bedeli", "toplam bedel", "işlem bedeli", "ihale bedeli",
                 "teklif tutarı", "en yüksek teklif", "toplam satış geliri", "yatırım tutarı", "pay devir bedeli")
FAM = {"new_contract": "Sözleşme / iş ilişkisi", "tender_result": "İhale", "merger_acquisition": "Satın alma / birleşme",
       "asset_acquisition": "Satın alma / birleşme", "asset_sale": "Varlık satışı", "share_transfer": "Pay devri"}
BINS = [0, 0.01, 0.05, 0.20, np.inf]
BLAB = ["< %1", "%1–5", "%5–20", "≥ %20"]


def main():
    # --- ilk KAP duyurusu olan anlasmalar
    ch = pd.read_csv("cikti_zincir/chain_events.csv", dtype={"kap_id": str}, parse_dates=["published_at"])
    cm = pd.read_csv("cikti_zincir/chains.csv")
    first = ch.sort_values("published_at").groupby("chain_id").head(1).merge(cm[["chain_id", "main_type"]], on="chain_id")
    first["aile"] = first["main_type"].map(FAM)
    first = first[first["aile"].notna()][["chain_id", "kap_id", "ticker", "published_at", "aile"]]

    # --- tutar
    f = pd.read_csv("cikti_tum/event_fields.csv", low_memory=False, dtype={"kap_id": str})
    f = f[f["kap_id"].isin(first["kap_id"]) & f["amount"].notna() & (f["amount"] > 0)
          & f["currency"].isin(["TL", "USD", "EUR"]) & f["label"].fillna("").str.lower().str.strip().isin(AMOUNT_LABELS)]
    amt = f.sort_values("amount").groupby("kap_id").tail(1)[["kap_id", "amount", "currency", "label"]]
    d = first.merge(amt, on="kap_id", how="left")
    kur = pd.read_csv("veri/kur_aylik.csv")
    d["ay"] = d["published_at"].dt.strftime("%Y-%m")
    d = d.merge(kur, on="ay", how="left")
    d["tutar_tl"] = np.select([d["currency"] == "TL", d["currency"] == "USD", d["currency"] == "EUR"],
                              [d["amount"], d["amount"] * d["usdtry"], d["amount"] * d["eurtry"]], np.nan)

    # --- piyasa degeri (~30 gun once)
    sh = pd.read_csv("cikti_zincir/shares_final.csv")[["ticker", "pay_sayisi"]]
    px = pd.read_csv("cikti_fiyat/prices.csv", usecols=["ticker", "kind", "date", "close"], parse_dates=["date"])
    px = px[px["kind"] == "stock"].sort_values("date")
    d["ref_date"] = (d["published_at"] - pd.Timedelta(days=30)).dt.normalize()
    d = pd.merge_asof(d.sort_values("ref_date"), px[["ticker", "date", "close"]].rename(columns={"date": "ref_date"}),
                      on="ref_date", by="ticker", direction="backward", tolerance=pd.Timedelta(days=10))
    d = d.merge(sh, on="ticker", how="left")
    d["piyasa_degeri"] = d["close"] * d["pay_sayisi"]
    d["oran"] = d["tutar_tl"] / d["piyasa_degeri"]
    d["boyut"] = pd.cut(d["oran"], BINS, labels=BLAB, right=False)

    # --- getiriler
    u = load()
    u["kap_id"] = u["kap_id"].astype(str)
    d = d.merge(u.drop(columns=["ticker", "published_at"], errors="ignore"), on="kap_id", how="inner")

    # --- sonuc (belirsiz baslangicli anlasmalar icin)
    deals = pd.read_csv("cikti_zincir/deals.csv", dtype={"start_kap_id": str})
    d = d.merge(deals[["start_kap_id", "outcome"]].rename(columns={"start_kap_id": "kap_id"}), on="kap_id", how="left")
    d.to_csv("cikti_zincir/deal_size.csv", index=False, encoding="utf-8-sig")

    print(f"ilk duyuru: {len(d)} | tutari olan: {d['tutar_tl'].notna().sum()} | piyasa degeri olan: {d['piyasa_degeri'].notna().sum()} | oran: {d['oran'].notna().sum()}")
    print("oran dagilimi:", d["oran"].describe(percentiles=[.1, .25, .5, .75, .9, .99]).round(4).to_dict())
    print(d["boyut"].value_counts(dropna=False).to_dict())

    def car(x, a, b):
        return x[[f"d{k:+d}" for k in range(a, b + 1)]].sum(axis=1)

    rows = []
    groups = [("Tümü", "Tümü", d)] + [("Tümü", b, x) for b, x in d.groupby("boyut", observed=True)] + \
             [(a, b, x) for (a, b), x in d.groupby(["aile", "boyut"], observed=True)] + [(a, "Tümü", x) for a, x in d.groupby("aile")]
    for aile, boyut, x in groups:
        for entry in (-20, -10, -5, -1):
            r = car(x, entry, 2)
            rows.append({"aile": aile, "boyut": boyut, "giris_gunu": entry, "n": len(x), "ort_pct": 100 * r.mean(),
                         "medyan_pct": 100 * r.median(), "kazanan_pct": 100 * (r > 0).mean(),
                         "t": clustered_t(r, x["event_day"]) if len(x) >= 20 else np.nan})
    g = pd.DataFrame(rows)
    g.to_csv("cikti_zincir/rumor_entry_by_size.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 220)
    print(g[(g.aile == "Tümü") & (g.giris_gunu.isin([-20, -5]))].round(2).to_string(index=False))
    print(g[(g.aile != "Tümü") & (g.giris_gunu == -20) & (g.n >= 30)].round(2).to_string(index=False))

    # Gerceklesme orani buyukluge gore (belirsiz baslangicli, sonucu belli)
    s = d[d["outcome"].notna() & (d["outcome"] != "devam_ediyor")]
    sr = s.groupby("boyut", observed=True).agg(n=("outcome", "size"), basarili_pct=("outcome", lambda z: 100 * (z == "basarili").mean())).reset_index()
    sr.to_csv("cikti_zincir/success_by_size.csv", index=False)
    print(sr.round(1).to_string(index=False))
    # Basarisiz/sessiz anlasmalarda duyuru sonrasi (kayip tarafi icin dolayli gosterge)
    for b, x in s.groupby("boyut", observed=True):
        for o in ["basarili", "sonuc_aciklanmadi"]:
            y = x[x.outcome == o]
            if len(y) >= 10:
                print(b, o, len(y), "ilk duyuru 0..+20:", round(100 * car(y, 0, 20).mean(), 2), "| -20..+20:", round(100 * car(y, -20, 20).mean(), 2))


if __name__ == "__main__":
    main()
