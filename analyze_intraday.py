"""Saatlik parcalarin tur ve GPT grubuna gore ozeti (Adim 4b).
Yontem analyze.py ile ayni: gun bazinda kumelenmis t, |t| >= 3 guclu."""
import numpy as np, pandas as pd
from pathlib import Path
from analyze import clustered_t, TR_NAMES
OUT = Path("cikti_analiz"); OUT.mkdir(exist_ok=True)
i = pd.read_csv("cikti_saatlik/intraday_events.csv")
e = pd.read_csv("cikti_tum/events.csv", low_memory=False)
r = pd.read_csv("cikti_getiri/event_returns.csv", low_memory=False, parse_dates=["event_day"])
d = i.merge(e[["kap_id", "event_type", "sentiment_score", "is_low_signal"]], on="kap_id").merge(r[["kap_id", "event_day"]], on="kap_id")
# Taban: ayni hissede 10 islem gunu once, ayni saatte (haber olmayan gun) olculen parcalarin
# vaka (seans ici / disi) ve ay bazinda ortalamasi. Haber parcalarindan cikarilir.
pl = pd.read_csv("cikti_saatlik/intraday_placebo_10.csv").merge(r[["kap_id", "event_day"]], on="kap_id")
pl["ay"] = pl["event_day"].dt.to_period("M")
d["ay"] = d["event_day"].dt.to_period("M")
ALL = ["gap", "first_hour", "rest_day", "to_d2", "pre_same_day", "news_hour"]
base = pl.groupby(["case", "ay"])[ALL].mean()
base_case = pl.groupby("case")[ALL].mean()
b = d[["case", "ay"]].merge(base.reset_index(), on=["case", "ay"], how="left")
for c in ALL:
    fill = d["case"].map(base_case[c])
    d[c] = d[c] - b[c].fillna(fill).to_numpy()
print("Plasebo taban (vaka ortalamasi, %):"); print((base_case * 100).round(3).to_string())

SEG = {"seans_disi": ["gap", "first_hour", "rest_day", "to_d2"], "seans_ici": ["pre_same_day", "news_hour", "rest_day", "to_d2"]}

def summ(x, segs):
    rec = {"n": len(x.dropna(subset=segs))}
    x = x.dropna(subset=segs)
    for s in segs:
        rec[f"{s}_pct"] = x[s].mean() * 100
        rec[f"{s}_t"] = clustered_t(x[s], x["event_day"])
    return rec

rows = []
for (case, et), x in d.groupby(["case", "event_type"]):
    rows.append({"case": case, "event_type": et, "tur": TR_NAMES.get(et, et), **summ(x, SEG[case])})
by = pd.DataFrame(rows)
by.to_csv(OUT / "intraday_by_type.csv", index=False, encoding="utf-8-sig")

g = d[~d["is_low_signal"].astype(bool)].copy()
bins = [-11, -5.5, -0.5, 0.5, 5.5, 11]
labels = ["Çok olumsuz (≤ -6)", "Olumsuz (-5..-1)", "Nötr (0)", "Olumlu (1..5)", "Çok olumlu (≥ 6)"]
g["skor_grubu"] = pd.cut(g["sentiment_score"], bins=bins, labels=labels)
rows = []
for (case, b), x in g.groupby(["case", "skor_grubu"], observed=True):
    rows.append({"case": case, "skor_grubu": b, **summ(x, SEG[case])})
gb = pd.DataFrame(rows); gb.to_csv(OUT / "intraday_by_gpt.csv", index=False, encoding="utf-8-sig")

pd.set_option("display.width", 250)
for case in SEG:
    t = by[(by.case == case) & (by.n >= 150)].copy()
    t["key"] = t[[f"{s}_t" for s in SEG[case]]].abs().max(axis=1)
    print("\n==", case); print(t.sort_values("key", ascending=False).drop(columns=["case", "event_type", "key"]).round(2).head(16).to_string(index=False))
    print(gb[gb.case == case].drop(columns="case").round(2).to_string(index=False))
