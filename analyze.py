"""
Olay istatistikleri (Adim 4)

Girdi : cikti_tum/events.csv, cikti_getiri/event_returns.csv, cikti_getiri/event_ar_path.csv
Cikti : cikti_analiz/*.csv  (rapor tablolari ve grafik verileri)

Yontem notlari
- Orneklem: kullanilabilir (usable) ve olay grubunun ilk haberi (is_first_in_group).
- Taban duzeltmesi: Her ay icin, o ay olan tum haberlerin olaydan uzak gunlerindeki
  (|gun| >= 10) ortalama gunluk anormal getiri "taban" kabul edilir ve her gunden
  cikarilir. Boylece o donem ortalama hissenin endeksten iyi/kotu gitmesi habere
  atfedilmez. Bundan sonraki tum CAR'lar "fazla getiri" (excess) olarak okunur.
- Istatistiksel anlamlilik: Ayni gun olan haberler birbirinden bagimsiz degil
  (piyasa ayni gun hepsini etkiler). Bu yuzden once her olay gunu icin ortalama
  alinir, t istatistigi gunler uzerinden hesaplanir (gun bazinda kumeleme).
- Coklu test: ~27 tur x 4 pencere test ediliyor. |t| >= 3 esigi kullaniliyor
  (yaklasik Bonferroni duzeltmesi).
"""
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("cikti_analiz")
OUT.mkdir(exist_ok=True)
DAYS = list(range(-20, 21))
DCOLS = [f"d{k:+d}" for k in DAYS]
WIN = {"pre20": (-20, -1), "pre5": (-5, -1), "d0_2": (0, 2), "post3_20": (3, 20)}
T_SIG = 3.0

TR_NAMES = {
    "share_buyback": "Pay geri alımı", "new_contract": "Yeni sözleşme", "tender_result": "İhale sonucu",
    "asset_sale": "Varlık satışı", "merger_acquisition": "Birleşme / satın alma", "asset_acquisition": "Varlık alımı",
    "financial_results": "Finansal sonuçlar", "dividend_distribution": "Temettü", "capital_increase": "Sermaye artırımı",
    "share_transfer": "Pay devri", "insider_share_trade": "İçeriden pay alım-satımı", "debt_issuance": "Borçlanma aracı ihracı",
    "debt_repayment": "Borçlanma aracı itfası", "rating_action": "Kredi notu", "regulatory_approval": "Düzenleyici onay",
    "litigation": "Dava / ceza", "guidance_revision": "Beklenti / hedef açıklaması", "operational_update": "Operasyonel güncelleme",
    "corporate_governance": "Kurumsal yönetim", "general_assembly": "Genel kurul", "board_activity_report": "Faaliyet raporu",
    "related_party_transaction": "İlişkili taraf işlemi", "valuation_report": "Değerleme raporu (GYO)",
    "routine_disclosure": "Rutin bildirim", "financial_calendar": "Finansal takvim", "contract_termination": "Sözleşme feshi",
    "other": "Diğer", "executive_departure": "Üst yönetim ayrılığı",
}


def clustered_t(values, days):
    """Gun bazinda kumelenmis t: once her gunun ortalamasi, sonra gunler uzerinden t."""
    s = pd.Series(values.to_numpy(), index=days.to_numpy()).dropna()
    if len(s) < 10:
        return np.nan
    by_day = s.groupby(level=0).mean()
    if len(by_day) < 10 or by_day.std(ddof=1) == 0:
        return np.nan
    return by_day.mean() / (by_day.std(ddof=1) / np.sqrt(len(by_day)))


def load():
    e = pd.read_csv("cikti_tum/events.csv", low_memory=False)
    r = pd.read_csv("cikti_getiri/event_returns.csv", low_memory=False, parse_dates=["event_day"])
    p = pd.read_csv("cikti_getiri/event_ar_path.csv")
    d = e.merge(r, on="kap_id").merge(p, on="kap_id")
    u = d[d["usable"] & d["is_first_in_group"]].copy()

    # Aylik taban
    u["month"] = u["event_day"].dt.to_period("M")
    far = [c for c, k in zip(DCOLS, DAYS) if abs(k) >= 10]
    base = u[far].mean(axis=1).groupby(u["month"]).mean()
    u["baseline"] = u["month"].map(base)
    for c in DCOLS:
        u[c] = u[c] - u["baseline"]
    for w, (lo, hi) in WIN.items():
        u[w] = u[[f"d{k:+d}" for k in range(lo, hi + 1)]].sum(axis=1)
    u["type_tr"] = u["event_type"].map(TR_NAMES).fillna(u["event_type"])
    u["year"] = u["event_day"].dt.year
    return u


def summarize(g, label_cols):
    rows = []
    for key, x in g:
        key = key if isinstance(key, tuple) else (key,)
        rec = dict(zip(label_cols, key))
        rec["n"] = len(x)
        for w in WIN:
            rec[f"{w}_mean_pct"] = x[w].mean() * 100
            rec[f"{w}_median_pct"] = x[w].median() * 100
            rec[f"{w}_t"] = clustered_t(x[w], x["event_day"])
        rec["d0_2_hit_rate"] = (x["d0_2"] > 0).mean()
        rec["abn_volume_median"] = x["abn_log_volume_0_2"].median()
        rows.append(rec)
    return pd.DataFrame(rows)


def leakage(df):
    """Haberle ilgili toplam hareketin ne kadari haberden once gerceklesti?
    Sadece onceki ve haber gunu hareketi ayni yonde ve haber gunu tepkisi anlamliysa hesaplanir."""
    pre, rx = df["pre20_mean_pct"], df["d0_2_mean_pct"]
    ok = (np.sign(pre) == np.sign(rx)) & (df["d0_2_t"].abs() >= T_SIG)
    return np.where(ok, pre / (pre + rx), np.nan)


def main():
    u = load()
    print(f"Orneklem: {len(u)} olay, {u.ticker.nunique()} hisse, {u.event_day.min().date()} - {u.event_day.max().date()}")

    # 1) Tur bazinda ozet
    by_type = summarize(u.groupby(["event_type", "type_tr"]), ["event_type", "type_tr"])
    by_type["leakage_share"] = leakage(by_type)
    by_type["significant_d0_2"] = by_type["d0_2_t"].abs() >= T_SIG
    by_type["significant_post"] = by_type["post3_20_t"].abs() >= T_SIG
    by_type = by_type.sort_values("d0_2_t", ascending=False)
    by_type.to_csv(OUT / "by_type.csv", index=False, encoding="utf-8-sig")

    # Tum olaylar referans satiri
    allrow = summarize([("all", u)], ["event_type"])
    allrow.to_csv(OUT / "all_events.csv", index=False, encoding="utf-8-sig")

    # 2) Gun gun kumulatif yol (tur bazinda)
    paths = []
    for t, x in u.groupby("event_type"):
        cum = x[DCOLS].mean().cumsum() * 100
        for k, v in zip(DAYS, cum):
            paths.append({"event_type": t, "type_tr": TR_NAMES.get(t, t), "day": k, "cum_excess_pct": v, "n": len(x)})
    pd.DataFrame(paths).to_csv(OUT / "paths_by_type.csv", index=False, encoding="utf-8-sig")

    # 3) Yil bazinda kararlilik (haber gunu tepkisi)
    stab = summarize(u.groupby(["event_type", "year"]), ["event_type", "year"])[["event_type", "year", "n", "d0_2_mean_pct", "d0_2_t"]]
    stab.to_csv(OUT / "stability_by_year.csv", index=False, encoding="utf-8-sig")
    main_sign = by_type.set_index("event_type")["d0_2_mean_pct"].apply(np.sign)
    stab["same_sign"] = np.sign(stab["d0_2_mean_pct"]) == stab["event_type"].map(main_sign)
    consist = stab[stab["n"] >= 30].groupby("event_type").agg(years=("year", "size"), years_same_sign=("same_sign", "sum")).reset_index()
    consist.to_csv(OUT / "stability_summary.csv", index=False)

    # 4) Seans ici / sonrasi
    sess = summarize(u.groupby(["event_type", "session_flag"]), ["event_type", "session_flag"])
    sess.to_csv(OUT / "by_session.csv", index=False, encoding="utf-8-sig")

    # 5) GPT skoru
    g = u[~u["is_low_signal"].astype(bool)].copy()
    bins = [-11, -5.5, -0.5, 0.5, 5.5, 11]
    labels = ["Çok olumsuz (≤ -6)", "Olumsuz (-5..-1)", "Nötr (0)", "Olumlu (1..5)", "Çok olumlu (≥ 6)"]
    g["score_bucket"] = pd.cut(g["sentiment_score"], bins=bins, labels=labels)
    gb = summarize(g.groupby("score_bucket", observed=True), ["score_bucket"])
    gb.to_csv(OUT / "gpt_buckets.csv", index=False, encoding="utf-8-sig")
    gpaths = []
    for b, x in g.groupby("score_bucket", observed=True):
        cum = x[DCOLS].mean().cumsum() * 100
        for k, v in zip(DAYS, cum):
            gpaths.append({"score_bucket": b, "day": k, "cum_excess_pct": v, "n": len(x)})
    pd.DataFrame(gpaths).to_csv(OUT / "paths_by_gpt.csv", index=False, encoding="utf-8-sig")

    # Yil bazinda rank korelasyonu (IC): skor vs haber gunu tepkisi
    ic = g.groupby("year").apply(lambda x: pd.Series({
        "n": len(x),
        "ic_d0_2": x["sentiment_score"].corr(x["d0_2"], method="spearman"),
        "ic_pre20": x["sentiment_score"].corr(x["pre20"], method="spearman"),
        "ic_post": x["sentiment_score"].corr(x["post3_20"], method="spearman"),
    }), include_groups=False).reset_index()
    ic.to_csv(OUT / "gpt_ic_by_year.csv", index=False)

    # GPT skoru, olay turunun otesinde bilgi katiyor mu?
    # Tur ortalamasini cikar, kalan (tur ici) tepkiyle skorun iliskisine bak.
    g["d0_2_within"] = g["d0_2"] - g.groupby("event_type")["d0_2"].transform("mean")
    type_mean = g.groupby("event_type")["d0_2"].transform("mean")
    rest = {
        "ic_score_total": g["sentiment_score"].corr(g["d0_2"], method="spearman"),
        "ic_type_mean_only": type_mean.corr(g["d0_2"], method="spearman"),
        "ic_score_within_type": g["sentiment_score"].corr(g["d0_2_within"], method="spearman"),
        "n": len(g),
    }
    pd.DataFrame([rest]).to_csv(OUT / "gpt_vs_type.csv", index=False)

    print(by_type[["type_tr", "n", "pre20_mean_pct", "d0_2_mean_pct", "d0_2_t", "post3_20_mean_pct", "post3_20_t", "d0_2_hit_rate", "leakage_share"]].round(2).to_string(index=False))
    print(allrow[["n", "pre20_mean_pct", "d0_2_mean_pct", "post3_20_mean_pct"]].round(2).to_string(index=False))
    print(gb[["score_bucket", "n", "pre20_mean_pct", "d0_2_mean_pct", "d0_2_t", "post3_20_mean_pct", "post3_20_t"]].round(2).to_string(index=False))
    print(ic.round(3).to_string(index=False))
    print(rest)
    print(consist.merge(by_type[["event_type", "significant_d0_2"]]).query("significant_d0_2").to_string(index=False))


if __name__ == "__main__":
    main()
