"""Zaman bolmeli test: 2016-2022 'kurulus' donemi, 2023-2026 'test' donemi.
Ayni senaryolar iki donemde ayri ayri olculur; sirket gecmisi skoru yalnizca
kurulus doneminden hesaplanip test donemindeki anlasmalari tahmin eder.
Cikti: cikti_analiz/oos_senaryolar.csv, oos_sirket_gecmisi.csv
"""
import numpy as np, pandas as pd
import analyze

SPLIT = pd.Timestamp("2023-01-01")
PRIOR_N = 4


def stats(v, days):
    v = pd.Series(v).dropna()
    if len(v) < 3:
        return dict(n=len(v), ort=np.nan, med=np.nan, kaz=np.nan, t=np.nan)
    return dict(n=len(v), ort=100 * v.mean(), med=100 * v.median(), kaz=100 * (v > 0).mean(),
                t=analyze.clustered_t(v, pd.Series(days).loc[v.index]))


def main():
    rows = []
    # --- Anlasma senaryolari
    d = pd.read_csv("cikti_zincir/deal_size.csv", parse_dates=["published_at"], low_memory=False)
    d["donem"] = np.where(d.published_at < SPLIT, "2016–2022", "2023–2026")
    d["giris"] = d["pre20"] + d["d0_2"]
    for b in ["Tümü", "< %1", "%1–5", "%5–20", "≥ %20"]:
        for per, g in d.groupby("donem"):
            x = g if b == "Tümü" else g[g.boyut == b]
            u = x[x.usable == True]
            s = x[x.outcome.notna() & (x.outcome != "devam_ediyor")]
            rec = dict(senaryo=f"Anlaşma {b}", donem=per, gercek=100 * (s.outcome == "basarili").mean() if len(s) else np.nan, n_sonuc=len(s))
            rec.update(stats(u.giris.reset_index(drop=True), u.event_day.reset_index(drop=True)))
            rows.append(rec)
    # --- Sermaye artirimi
    p = pd.read_csv("cikti_sermaye/processes.csv", parse_dates=["yk_tarih", "ilk_gun"])
    p = p[p.sonuc != "devam"]
    p["donem"] = np.where(p.yk_tarih < SPLIT, "2016–2022", "2023–2026")
    groups = {"Bedelsiz (hepsi)": p.tur == "bedelsiz", "Bedelsiz %100'den az": (p.tur == "bedelsiz") & (p.boyut == "%100'den az"),
              "Bedelsiz %100–300": (p.tur == "bedelsiz") & (p.boyut == "%100–300"),
              "Bedelsiz %300 ve üstü": (p.tur == "bedelsiz") & (p.boyut == "%300 ve üstü"),
              "Bedelli": p.tur == "bedelli", "Tahsisli": p.tur == "tahsisli"}
    for name, msk in groups.items():
        for per, g in p[msk].groupby("donem"):
            rec = dict(senaryo=name, donem=per, gercek=100 * (g.sonuc == "onaylandi").mean(), n_sonuc=len(g))
            rec.update(stats(g.ilk_soylenti_al.reset_index(drop=True), g.ilk_gun.reset_index(drop=True)))
            rows.append(rec)
    s = pd.DataFrame(rows)
    s.to_csv("cikti_analiz/oos_senaryolar.csv", index=False, encoding="utf-8-sig")
    w = s.pivot(index="senaryo", columns="donem", values=["n", "gercek", "ort", "med", "kaz", "t"]).round(1)
    order = [f"Anlaşma {b}" for b in ["Tümü", "< %1", "%1–5", "%5–20", "≥ %20"]] + list(groups)
    pd.set_option("display.width", 250)
    print(w.reindex(order).to_string())

    # --- Sirket gecmisi: kurulus doneminden skor, test doneminde sonuc
    dl = pd.read_csv("cikti_zincir/deals.csv", parse_dates=["start_date"])
    dl = dl[dl.outcome.notna() & (dl.outcome != "devam_ediyor")]
    dl["ok"] = (dl.outcome == "basarili").astype(float)
    tr, te = dl[dl.start_date < SPLIT], dl[dl.start_date >= SPLIT].copy()
    base = tr.ok.mean()
    sc = tr.groupby("ticker").ok.agg(["sum", "count"])
    sc["skor"] = (sc["sum"] + PRIOR_N * base) / (sc["count"] + PRIOR_N)
    te["skor"] = te.ticker.map(sc.skor)
    te["gecmis_n"] = te.ticker.map(sc["count"]).fillna(0)
    te["grup"] = np.where(te.gecmis_n == 0, "Geçmişi yok",
                 np.where(te.skor < base - 0.03, "Zayıf geçmiş", np.where(te.skor > base + 0.03, "Güçlü geçmiş", "Ortalama")))
    o = te.groupby("grup").agg(n=("ok", "size"), gerceklesme=("ok", lambda z: 100 * z.mean()),
                               ort_skor=("skor", lambda z: 100 * z.mean()))
    # Basit dogruluk: Brier skoru, skor vs taban
    k = te[te.skor.notna()]
    brier_skor = ((k.skor - k.ok) ** 2).mean()
    brier_taban = ((base - k.ok) ** 2).mean()
    o.loc["_ozet", "n"] = len(k)
    o.loc["_ozet", "gerceklesme"] = 100 * k.ok.mean()
    o.loc["_ozet", "ort_skor"] = 100 * base
    o["brier_skor"] = np.nan
    o.loc["_ozet", "brier_skor"] = brier_skor
    o["brier_taban"] = np.nan
    o.loc["_ozet", "brier_taban"] = brier_taban
    o.to_csv("cikti_analiz/oos_sirket_gecmisi.csv", encoding="utf-8-sig")
    print(f"\nKurulus donemi taban oran: {100*base:.1f}%  (n={len(tr)}), test n={len(te)}")
    print(o.round(3).to_string())


if __name__ == "__main__":
    main()
