"""
Anlasma tamamlanma oranlari ve fiyat (Adim 5b)

Evren: Ilk duyurusunda sonucu belli olmayan anlasmalar (tek bildirimlik zincirler dahil).
  Baslangic asamasi: soylenti_yaniti, olagan_disi_hareket, gorusme, onay_bekliyor
  (ihale teklifi dahil); satin alma / satis / pay devri icin ayrica imza (kapanis bekleniyor).
Basari tanimi aileye gore:
  Sozlesme ve ihale : imza, onaylandi (ihale kesinlesmesi) ya da tamamlandi
  Satin alma, varlik satisi, pay devri : tamamlandi
Sonuc:
  basarili | iptal | sonuc_aciklanmadi (son bildirimden bu yana >= 365 gun ses yok) | devam_ediyor
"""
from pathlib import Path

import numpy as np
import pandas as pd

from analyze import clustered_t, load

OUT = Path("cikti_zincir")
FAMILY = {"new_contract": "Sözleşme / iş ilişkisi", "tender_result": "İhale",
          "merger_acquisition": "Satın alma / birleşme", "asset_acquisition": "Satın alma / birleşme",
          "asset_sale": "Varlık satışı", "share_transfer": "Pay devri"}
CLOSE_FAMS = {"Satın alma / birleşme", "Varlık satışı", "Pay devri"}
EARLY = {"soylenti_yaniti", "olagan_disi_hareket", "gorusme", "onay_bekliyor"}
STAGE_TR = {"soylenti_yaniti": "Söylenti yanıtı", "olagan_disi_hareket": "Olağan dışı hareket bildirimi",
            "gorusme": "Görüşme / niyet", "onay_bekliyor": "Teklif / onay bekliyor", "imza": "İmza (kapanış bekleniyor)"}


def main():
    ev = pd.read_csv(OUT / "chain_events.csv", parse_dates=["published_at"], dtype={"kap_id": str})
    ch = pd.read_csv(OUT / "chains.csv")
    ev = ev.merge(ch[["chain_id", "main_type"]], on="chain_id")
    ev["family"] = ev["main_type"].map(FAMILY)
    ev = ev[ev["family"].notna()].sort_values(["chain_id", "published_at"])
    data_end = ev["published_at"].max()

    u = load()  # taban duzeltilmis getiriler (analyze.py)
    u["kap_id"] = u["kap_id"].astype(str)
    ret = u.set_index("kap_id")[["pre20", "d0_2", "post3_20", "event_day"]]

    rows = []
    for cid, g in ev.groupby("chain_id"):
        fam = g["family"].iat[0]
        st = list(g["stage"])
        start = st[0]
        early = start in EARLY or (start == "imza" and fam in CLOSE_FAMS)
        if not early:
            continue
        succ_set = {"tamamlandi"} if fam in CLOSE_FAMS else {"imza", "onaylandi", "tamamlandi"}
        i_succ = next((i for i, s in enumerate(st) if i > 0 and s in succ_set), None)
        i_fail = next((i for i, s in enumerate(st) if s == "iptal"), None)
        if i_fail is not None and (i_succ is None or i_fail < i_succ):
            outcome, i_res = "iptal", i_fail
        elif i_succ is not None:
            outcome, i_res = "basarili", i_succ
        else:
            quiet = (data_end - g["published_at"].iat[-1]).days
            outcome, i_res = ("sonuc_aciklanmadi" if quiet >= 365 else "devam_ediyor"), None
        k0 = g["kap_id"].iat[0]
        kr = g["kap_id"].iat[i_res] if i_res is not None else None
        rec = {"chain_id": cid, "ticker": g["ticker"].iat[0], "family": fam, "start_stage": start,
               "start_date": g["published_at"].iat[0], "n_events": len(g), "outcome": outcome,
               "days_to_result": (g["published_at"].iat[i_res] - g["published_at"].iat[0]).days if i_res is not None else np.nan,
               "start_kap_id": k0, "result_kap_id": kr, "subject": g["subject"].dropna().iat[0] if g["subject"].notna().any() else None,
               "kap_url": g["kap_url"].iat[0]}
        if k0 in ret.index:
            rec.update(start_pre20=ret.at[k0, "pre20"], start_d0_2=ret.at[k0, "d0_2"], start_post=ret.at[k0, "post3_20"], start_day=ret.at[k0, "event_day"])
        if kr is not None and kr in ret.index:
            rec.update(result_d0_2=ret.at[kr, "d0_2"], result_day=ret.at[kr, "event_day"])
        rows.append(rec)
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "deals.csv", index=False, encoding="utf-8-sig")

    resolved = d[d["outcome"] != "devam_ediyor"]
    print(f"Belirsiz baslangicli anlasma: {len(d)}; sonucu belli: {len(resolved)}")
    print(d["outcome"].value_counts().to_dict())

    def rates(x):
        n = len(x)
        r = x["outcome"].value_counts()
        return pd.Series({"n": n, "basarili_pct": 100 * r.get("basarili", 0) / n, "iptal_pct": 100 * r.get("iptal", 0) / n,
                          "aciklanmadi_pct": 100 * r.get("sonuc_aciklanmadi", 0) / n,
                          "medyan_gun": x.loc[x.outcome == "basarili", "days_to_result"].median()})

    fam = resolved.groupby("family").apply(rates, include_groups=False).reset_index()
    stg = resolved.groupby("start_stage").apply(rates, include_groups=False).reset_index()
    stg["start_stage_tr"] = stg["start_stage"].map(STAGE_TR)
    allr = rates(resolved)
    fam.to_csv(OUT / "rates_by_family.csv", index=False, encoding="utf-8-sig")
    stg.to_csv(OUT / "rates_by_stage.csv", index=False, encoding="utf-8-sig")
    print("\nTUM:", allr.round(1).to_dict())
    print(fam.round(1).to_string(index=False)); print(stg.round(1).to_string(index=False))

    # Sirket bazinda (en az 4 sonucu belli anlasma) + aile ortalamasina cekilmis oran
    prior_n = 4
    fam_rate = resolved.groupby("family")["outcome"].apply(lambda s: (s == "basarili").mean())
    co = resolved.groupby("ticker").agg(n=("outcome", "size"), basarili=("outcome", lambda s: (s == "basarili").sum()),
                                        beklenen=("family", lambda s: s.map(fam_rate).mean())).reset_index()
    co["ham_oran_pct"] = 100 * co["basarili"] / co["n"]
    co["duzeltilmis_oran_pct"] = 100 * (co["basarili"] + prior_n * co["beklenen"]) / (co["n"] + prior_n)
    co["fark_pct"] = co["duzeltilmis_oran_pct"] - 100 * co["beklenen"]
    co = co[co["n"] >= 4].sort_values("fark_pct", ascending=False)
    co.to_csv(OUT / "rates_by_company.csv", index=False, encoding="utf-8-sig")
    print("\nSirket (n>=4):", len(co)); print(co.head(8).round(1).to_string(index=False)); print(co.tail(8).round(1).to_string(index=False))

    # Fiyat: baslangic tepkisi sonuca gore; sonuc duyurusu tepkisi
    px = []
    for o, x in resolved.groupby("outcome"):
        rec = {"outcome": o, "n_start": int(x["start_d0_2"].notna().sum())}
        for c in ["start_pre20", "start_d0_2", "start_post"]:
            y = x.dropna(subset=[c])
            rec[c + "_pct"] = y[c].mean() * 100 if len(y) else np.nan
            rec[c + "_t"] = clustered_t(y[c], y["start_day"]) if len(y) >= 10 else np.nan
        y = x.dropna(subset=["result_d0_2"])
        rec["n_result"] = len(y)
        rec["result_d0_2_pct"] = y["result_d0_2"].mean() * 100 if len(y) else np.nan
        rec["result_d0_2_t"] = clustered_t(y["result_d0_2"], y["result_day"]) if len(y) >= 10 else np.nan
        px.append(rec)
    px = pd.DataFrame(px)
    px.to_csv(OUT / "price_by_outcome.csv", index=False, encoding="utf-8-sig")
    print("\nFiyat:"); print(px.round(2).to_string(index=False))

    # Fiyatin ima ettigi olasilik: baslangicta p*V, basari haberinde (1-p)*V, iptalde -p*V  ->  p = -Rf / (Rs - Rf)
    rs = px.set_index("outcome").get("result_d0_2_pct")
    if rs is not None and "basarili" in rs and "iptal" in rs and np.isfinite(rs["basarili"]) and np.isfinite(rs["iptal"]) and rs["basarili"] > rs["iptal"]:
        p_impl = -rs["iptal"] / (rs["basarili"] - rs["iptal"])
        p_real = (resolved["outcome"] == "basarili").mean()
        pd.DataFrame([{"ima_edilen_olasilik_pct": 100 * p_impl, "gerceklesen_oran_pct": 100 * p_real,
                       "basari_tepkisi_pct": rs["basarili"], "iptal_tepkisi_pct": rs["iptal"]}]).to_csv(OUT / "implied_prob.csv", index=False)
        print(f"\nIma edilen olasilik: %{100*p_impl:.0f} | gerceklesen basari orani: %{100*p_real:.0f}")

    # Soylenti ve olagan disi hareket: ayni hissede 180 gun icinde herhangi bir anlasma bildirimi (bagli olmasa da)
    allev = pd.read_csv(OUT / "chain_events.csv", parse_dates=["published_at"])
    deals_ev = allev[allev["stage"].isin(["imza", "onaylandi", "tamamlandi"])]
    rr = []
    for r in allev[allev["stage"].isin(["soylenti_yaniti", "olagan_disi_hareket"])].itertuples():
        later = deals_ev[(deals_ev.ticker == r.ticker) & (deals_ev.published_at > r.published_at) &
                         (deals_ev.published_at <= r.published_at + pd.Timedelta(days=180))]
        rr.append({"kap_id": r.kap_id, "stage": r.stage, "followed_180d": len(later) > 0,
                   "censored": (data_end - r.published_at).days < 180})
    rr = pd.DataFrame(rr)
    rr = rr[~rr.censored]
    rs2 = rr.groupby("stage")["followed_180d"].agg(["size", "mean"]).reset_index()
    rs2["mean"] *= 100
    rs2.to_csv(OUT / "rumor_followup.csv", index=False)
    print("\nSoylenti/olagan disi -> 180 gunde anlasma bildirimi:"); print(rs2.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
