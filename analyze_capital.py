"""
Bedelsiz / bedelli sermaye artirimi surecleri (Adim 7)

KAP "Sermaye Artirimi - Azaltimi Islemlerine Iliskin Bildirim" formlari surecin her asamasinin
tarihini ayri alanda verir. Ayni surecin tum bildirimleri (ilk karar + guncellemeler)
"hisse + Yonetim Kurulu Karar Tarihi" anahtariyla birlestirilir.

Cikti:
  cikti_sermaye/processes.csv  : surec basina tek satir (tur, oran, asama tarihleri, sonuc, fiyat)
  cikti_sermaye/summary_*.csv  : onay orani, sureler, fiyat tepkileri
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd

from analyze import clustered_t, load

OUT = Path("cikti_sermaye")
OUT.mkdir(exist_ok=True)
D = r"(\d{2}[./]\d{2}[./]\d{4})"
NUM = r"([\d.]+(?:,\d+)?)"
FIELDS = {
    "yk": r"Yönetim Kurulu Karar Tarihi\s*" + D,
    "spk_basvuru": r"(?<!Tadiline İlişkin )SPK Başvuru Tarihi\s*" + D,
    "spk_sonuc": r"(?<!Tadiline İlişkin )SPK Başvuru(?:su)? Sonucu\s*([A-ZÇĞİÖŞÜa-zçğıöşü ]{2,30}?)(?=\s*(?:SPK|Sermaye|Rüçhan|Bedelsiz|Kayıt|Ödeme|Ana|Sözleşme|Hak|\n|$))",
    "spk_onay": r"(?<!Tadiline İlişkin )SPK Onay Tarihi\s*" + D,
    "bedelsiz_hak": r"Bedelsiz Pay Alma Hakkı Kullanım Başlangıç Tarihi\s*" + D,
    "ruchan_bas": r"Rüçhan Hakkı Kullanımı Başlangıç Tarihi\s*" + D,
    "tescil": r"Sermaye Tescil Tarihi\s*" + D,
    "mevcut": r"Mevcut Sermaye \(TL\)\s*" + NUM,
    "ulasilacak": r"Ulaşılacak Sermaye \(TL\)\s*" + NUM,
}
COMP = {k: re.compile(v) for k, v in FIELDS.items()}
BINS = [0, 1.0, 3.0, np.inf]
BLAB = ["%100'den az", "%100–300", "%300 ve üstü"]


def num(s):
    return float(s.replace(".", "").replace(",", ".")) if isinstance(s, str) else np.nan


def dt(s):
    return pd.to_datetime(s.replace("/", "."), format="%d.%m.%Y", errors="coerce") if isinstance(s, str) else pd.NaT


def parse(t):
    rec = {}
    for k, rx in COMP.items():
        m = rx.search(t)
        rec[k] = m.group(1).strip() if m else None
    rec["bedelsiz"] = "Bedelsiz Sermaye Artırımı" in t
    rec["bedelli"] = "Bedelli Sermaye Artırımı" in t
    rec["tahsisli"] = bool(re.search(r"tahsisli", t, re.I))
    rec["azaltim"] = bool(re.search(r"Sermaye Azaltımı|sermaye azaltım", t))
    # Not: formdaki "Iptal Edilen Pay Tutari" basligi vazgecme degildir.
    rec["vazgecme"] = bool(re.search(r"(?:sermaye artırımından|başvurusundan|başvurudan|artırım işleminden) vazgeç|"
                                     r"vazgeçilmesine karar|başvurunun geri çekil|başvurusunu geri çek|başvuru(?:nun)? iade edil", t, re.I))
    return rec


def main():
    e = pd.read_csv("cikti_tum/events.csv", low_memory=False, dtype={"kap_id": str}, parse_dates=["published_at"])
    tx = pd.read_pickle("cikti_tum/texts.pkl")
    tx["kap_id"] = tx["kap_id"].astype(str)
    x = e[e["disclosure_type"].fillna("").str.contains("Sermaye Artırımı - Azaltımı")].merge(tx, on="kap_id")
    p = pd.DataFrame([parse(t) for t in x["text"].fillna("")])
    x = pd.concat([x[["kap_id", "ticker", "published_at", "subject"]].reset_index(drop=True), p], axis=1)
    for c in ["yk", "spk_basvuru", "spk_onay", "bedelsiz_hak", "ruchan_bas", "tescil"]:
        x[c] = x[c].map(dt)
    for c in ["mevcut", "ulasilacak"]:
        x[c] = x[c].map(num)
    x = x[x["yk"].notna() & ~x["azaltim"]]
    end = e["published_at"].max()

    rows = []
    for (tk, yk), g in x.sort_values("published_at").groupby(["ticker", "yk"]):
        first = g.iloc[0]
        bz, bl = g["bedelsiz"].any(), g["bedelli"].any()
        tur = "karma" if (bz and bl) else ("bedelsiz" if bz else ("bedelli" if bl else "diger"))
        if tur == "bedelli" and g["tahsisli"].any():
            tur = "tahsisli"
        sonuc_txt = " ".join(g["spk_sonuc"].dropna().str.upper())
        onay = g["spk_onay"].dropna().min()
        onay_ilan = g.loc[g["spk_onay"].notna(), "published_at"].min()
        # Hak kullanimi, rucan ya da tescil tarihi varsa SPK onayi alinmis demektir.
        later_stage = g["bedelsiz_hak"].notna().any() or g["ruchan_bas"].notna().any() or g["tescil"].notna().any()
        if pd.notna(onay) or "ONAY" in sonuc_txt or later_stage:
            sonuc = "onaylandi"
        elif re.search(r"RED|OLUMSUZ|İADE", sonuc_txt) or g["vazgecme"].any():
            sonuc = "red_vazgecme"
        elif (end - g["published_at"].max()).days < 365:
            sonuc = "devam"
        else:
            sonuc = "sessiz"
        mev, ula = g["mevcut"].dropna(), g["ulasilacak"].dropna()
        oran = (ula.iat[0] / mev.iat[0] - 1) if len(mev) and len(ula) and mev.iat[0] > 0 else np.nan
        rows.append({
            "ticker": tk, "yk_tarih": yk, "tur": tur, "oran": oran,
            "ilk_ilan": first["published_at"], "ilk_kap_id": first["kap_id"], "n_bildirim": len(g),
            "spk_basvuru": g["spk_basvuru"].dropna().min(), "spk_onay": onay, "onay_ilan": onay_ilan,
            "onay_kap_id": g.loc[g["spk_onay"].notna(), "kap_id"].iloc[0] if g["spk_onay"].notna().any() else None,
            "bedelsiz_hak": g["bedelsiz_hak"].dropna().min(), "ruchan_bas": g["ruchan_bas"].dropna().min(),
            "tescil": g["tescil"].dropna().min(), "sonuc": sonuc, "konu": first["subject"],
        })
    pr = pd.DataFrame(rows).sort_values(["ticker", "ilk_ilan"]).reset_index(drop=True)
    # Ayni hisse ve turde, onaylanmamis bir surecin ardindan 540 gun icinde baslayan surec, onun devamidir
    # (sirketler sureci yeni bir YK karar tarihiyle guncelleyebiliyor). Birlestirilir: ilk ilan eskiden,
    # onay ve sonraki asamalar yeniden alinir.
    keep = []
    for (tk, tur), g in pr.groupby(["ticker", "tur"], sort=False):
        cur = None
        for i, row in g.iterrows():
            if cur is not None and pr.at[cur, "sonuc"] in ("sessiz", "devam") \
                    and (row["ilk_ilan"] - pr.at[cur, "ilk_ilan"]).days <= 540:
                for c in ["spk_basvuru", "spk_onay", "onay_ilan", "onay_kap_id", "bedelsiz_hak", "ruchan_bas", "tescil"]:
                    if pd.isna(pr.at[cur, c]) and pd.notna(row[c]):
                        pr.at[cur, c] = row[c]
                pr.at[cur, "sonuc"] = row["sonuc"]
                pr.at[cur, "n_bildirim"] += row["n_bildirim"]
                if pd.isna(pr.at[cur, "oran"]):
                    pr.at[cur, "oran"] = row["oran"]
                continue
            keep.append(i)
            cur = i
    pr = pr.loc[keep].reset_index(drop=True)
    pr["ilan_gecikme_gun"] = (pr["ilk_ilan"].dt.normalize() - pr["yk_tarih"]).dt.days
    pr["gun_onaya"] = (pr["spk_onay"] - pr["ilk_ilan"].dt.normalize()).dt.days
    pr["gun_hak"] = (pr["bedelsiz_hak"].fillna(pr["ruchan_bas"]) - pr["ilk_ilan"].dt.normalize()).dt.days
    pr["boyut"] = pd.cut(pr["oran"], BINS, labels=BLAB, right=False)

    # Fiyat: ilk ilan ve onay ilani tepkileri (taban duzeltilmis gunluk fazla getiri)
    u = load()
    u["kap_id"] = u["kap_id"].astype(str)
    r = u.set_index("kap_id")
    dcols = [f"d{k:+d}" for k in range(-20, 21)]
    for pre, kc in [("ilk", "ilk_kap_id"), ("onay", "onay_kap_id")]:
        sub = r.reindex(pr[kc].astype(str))
        pr[f"{pre}_once20"] = sub["pre20"].to_numpy()
        pr[f"{pre}_haber0_2"] = sub["d0_2"].to_numpy()
        pr[f"{pre}_sonra3_20"] = sub["post3_20"].to_numpy()
        pr[f"{pre}_gun"] = sub["event_day"].to_numpy()
        pr[f"{pre}_soylenti_al"] = sub[[f"d{k:+d}" for k in range(-20, 3)]].sum(axis=1, min_count=1).to_numpy()

    # Surec boyunca tutma: ilk ilandan sonraki gun -> onay ilanindan 2 gun sonra (gunluk fazla getiri)
    px = pd.read_csv("cikti_fiyat/prices.csv", usecols=["ticker", "date", "close"], parse_dates=["date"])
    C = px.pivot(index="date", columns="ticker", values="close").sort_index()
    m = C["XU100"].pct_change()
    R = C.pct_change(fill_method=None)
    beta = u.set_index("kap_id")["beta"] if "beta" in u.columns else None
    ret = pd.read_csv("cikti_getiri/event_returns.csv", usecols=["kap_id", "beta"], dtype={"kap_id": str}).set_index("kap_id")["beta"]
    base = u.groupby(u["event_day"].dt.to_period("M"))["baseline"].first()
    hold = []
    for row in pr.itertuples():
        if row.ticker not in R.columns or pd.isna(row.ilk_gun) or pd.isna(row.onay_gun):
            hold.append(np.nan)
            continue
        idx = R.index
        i0 = idx.searchsorted(row.ilk_gun) + 1          # ilk ilandan sonraki islem gunu
        i1 = idx.searchsorted(row.onay_gun) + 2          # onay ilanindan 2 gun sonra
        if i1 <= i0 or i1 >= len(idx):
            hold.append(np.nan)
            continue
        b = ret.get(str(row.ilk_kap_id), 1.0)
        b = 1.0 if not np.isfinite(b) else b
        seg = (R[row.ticker].iloc[i0:i1 + 1] - b * m.iloc[i0:i1 + 1])
        bl = base.get(pd.Period(row.ilk_gun, "M"), 0.0) * len(seg)
        hold.append(seg.sum(min_count=1) - bl)
    pr["surec_boyu_tut"] = hold
    pr.to_csv(OUT / "processes.csv", index=False, encoding="utf-8-sig")

    # --- Ozetler
    print(f"surec: {len(pr)}"); print(pr["tur"].value_counts().to_dict())
    print(pd.crosstab(pr["tur"], pr["sonuc"]))
    res = pr[pr["sonuc"] != "devam"]

    def summ(g):
        n = len(g)
        y = g.dropna(subset=["ilk_haber0_2"])
        z = g.dropna(subset=["onay_haber0_2"])
        h = g.dropna(subset=["surec_boyu_tut"])
        s = g.dropna(subset=["ilk_soylenti_al"])
        return pd.Series({
            "n": n, "onay_pct": 100 * (g["sonuc"] == "onaylandi").mean(),
            "red_vazgecme_pct": 100 * (g["sonuc"] == "red_vazgecme").mean(),
            "sessiz_pct": 100 * (g["sonuc"] == "sessiz").mean(),
            "medyan_gun_onaya": g["gun_onaya"].median(), "medyan_gun_hak": g["gun_hak"].median(),
            "ilk_once20_pct": 100 * y["ilk_once20"].mean(), "ilk_haber_pct": 100 * y["ilk_haber0_2"].mean(),
            "ilk_haber_t": clustered_t(y["ilk_haber0_2"], y["ilk_gun"]) if len(y) >= 10 else np.nan,
            "ilk_sonra_pct": 100 * y["ilk_sonra3_20"].mean(),
            "soylenti_al_pct": 100 * s["ilk_soylenti_al"].mean(), "soylenti_al_medyan": 100 * s["ilk_soylenti_al"].median(),
            "soylenti_al_kazanan": 100 * (s["ilk_soylenti_al"] > 0).mean(),
            "soylenti_al_t": clustered_t(s["ilk_soylenti_al"], s["ilk_gun"]) if len(s) >= 10 else np.nan,
            "onay_haber_pct": 100 * z["onay_haber0_2"].mean(),
            "onay_haber_t": clustered_t(z["onay_haber0_2"], z["onay_gun"]) if len(z) >= 10 else np.nan,
            "surec_tut_pct": 100 * h["surec_boyu_tut"].mean(), "surec_tut_medyan": 100 * h["surec_boyu_tut"].median(),
            "surec_tut_kazanan": 100 * (h["surec_boyu_tut"] > 0).mean(), "n_fiyat": len(y),
        })

    by_t = res.groupby("tur").apply(summ, include_groups=False).reset_index()
    by_s = res[res["tur"] == "bedelsiz"].groupby("boyut", observed=True).apply(summ, include_groups=False).reset_index()
    by_t.to_csv(OUT / "summary_by_type.csv", index=False, encoding="utf-8-sig")
    by_s.to_csv(OUT / "summary_bedelsiz_by_size.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    print(by_t.round(2).T.to_string())
    print(by_s.round(2).T.to_string())
    print("YK karari -> ilk KAP ilani gecikmesi (gun):", pr["ilan_gecikme_gun"].describe().round(1).to_dict())


if __name__ == "__main__":
    main()
