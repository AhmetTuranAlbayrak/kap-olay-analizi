"""
Saatlik veriyle haber tepkisinin parcalara ayrilmasi (Adim 4b)

Soru: Haberden sonra pozisyon alan biri hareketin ne kadarini yakalayabilir?

Girdi : saatlik fiyat dosyalari (<KOD>_1hour.csv / .xlsx), events.csv, event_returns.csv
Cikti : cikti_saatlik/intraday_events.csv (haber basina parcalar)

Zaman: Dosyalardaki saatler UTC'dir (CSV'lerdeki +03:00/+02:00 etiketi yanlis; Excel'deki
epoch zaman damgasi ve yaz/kis saati donemindeki kayma bunu dogruluyor). Her satir saatlik
dilimin BASLANGICIDIR. Europe/Istanbul'a cevrilir.

Piyasa: XU100'un saatlik verisi sadece 03.2025'ten var. Bu yuzden "piyasa" = ayni zaman
noktalarinda fiyati olan orneklem hisselerinin ortalama getirisi (esit agirlikli). Fazla
getiri = hisse getirisi - beta x piyasa getirisi (beta gunluk analizden).

Parcalar
  A) Seans DISINDA gelen haber (aksam, gece, sabah acilis oncesi, tatil):
     gap        : haberden onceki son kapanis -> olay gununun ilk acilisi (yakalanamaz)
     first_hour : ilk acilis -> ilk saatin kapanisi
     rest_day   : ilk saatin kapanisi -> gun kapanisi          (yakalanabilir)
     to_d2      : ilk saatin kapanisi -> 2 islem gunu sonra kapanis (yakalanabilir)
  B) Seans ICINDE gelen haber:
     pre_same_day : onceki gun kapanisi -> haberin geldigi saatin acilisi
     news_hour    : haberin geldigi saat (acilis -> kapanis)
     rest_day     : haberin geldigi saatin kapanisi -> gun kapanisi   (yakalanabilir)
     to_d2        : haberin geldigi saatin kapanisi -> 2 islem gunu sonra kapanis
  Gunun son dilimi (kapanis seansi) icinde gelen haber seans disi sayilir.

Kullanim:
    python build_intraday.py --hourly <klasor> --out cikti_saatlik
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

TZ = "Europe/Istanbul"


def read_one(path):
    if path.suffix == ".csv":
        d = pd.read_csv(path)
        t = pd.to_datetime(d["time"].astype(str).str.slice(0, 19))
    else:
        d = pd.read_excel(path)
        t = pd.to_datetime(d["Datetime"])
    out = pd.DataFrame({"t_utc": t, "open": d["open"], "close": d["close"], "volume": d.get("volume")})
    out["src"] = 1 if path.suffix == ".xlsx" else 0
    return out


def load_hourly(folder, tickers):
    parts = []
    for p in sorted(Path(folder).glob("*_1hour.*")):
        code = p.name.split("_1hour")[0]
        if code not in tickers or p.suffix not in (".csv", ".xlsx"):
            continue
        d = read_one(p)
        d["ticker"] = code
        parts.append(d)
    h = pd.concat(parts, ignore_index=True)
    h = (h.sort_values(["ticker", "t_utc", "src"])
          .drop_duplicates(["ticker", "t_utc"], keep="last").drop(columns="src"))
    h["t"] = h["t_utc"].dt.tz_localize("UTC").dt.tz_convert(TZ).dt.tz_localize(None)
    h["day"] = h["t"].dt.normalize()
    return h.reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hourly", required=True)
    ap.add_argument("--events", default="cikti_tum/events.csv")
    ap.add_argument("--returns", default="cikti_getiri/event_returns.csv")
    ap.add_argument("--out", default="cikti_saatlik")
    ap.add_argument("--shift", type=int, default=0,
                    help="Plasebo: haberi ayni saatte N islem gunu oncesine kaydir (taban olcumu icin)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(exist_ok=True)

    ev = pd.read_csv(a.events, parse_dates=["published_at"], low_memory=False)
    rt = pd.read_csv(a.returns, low_memory=False)
    ev = ev.merge(rt[["kap_id", "beta", "usable"]], on="kap_id")
    ev = ev[ev["usable"] & ev["is_first_in_group"]].copy()
    tickers = set(ev["ticker"])

    h = load_hourly(a.hourly, tickers)
    print(f"saatlik: {len(h)} satir, {h.ticker.nunique()} hisse, {h.t.min()} - {h.t.max()}")

    # Gun ici yapi: her hisse-gun icin dilim sirasi
    h = h.sort_values(["ticker", "t"])
    O = h.pivot(index="t", columns="ticker", values="open")
    C = h.pivot(index="t", columns="ticker", values="close")
    times = O.index
    cols = {t: i for i, t in enumerate(O.columns)}
    Ov, Cv = O.to_numpy(), C.to_numpy()

    # Piyasa genelinde gunluk takvim: her gunun dilimleri (en az 30 hissede veri olan dilimler)
    n_per_t = np.isfinite(Cv).sum(axis=1)
    valid_t = times[n_per_t >= 30]
    days = pd.Series(valid_t).groupby(pd.Series(valid_t).dt.normalize()).agg(list)
    day_index = list(days.index)
    tpos = {t: i for i, t in enumerate(times)}

    def seg(j, p0, p1):
        """(zaman, 'o'|'c') noktalari arasi hisse ve piyasa getirisi."""
        (t0, k0), (t1, k1) = p0, p1
        i0, i1 = tpos[t0], tpos[t1]
        a0 = (Ov if k0 == "o" else Cv)[i0]
        a1 = (Ov if k1 == "o" else Cv)[i1]
        both = np.isfinite(a0) & np.isfinite(a1) & (a0 > 0)
        if not both[j]:
            return np.nan, np.nan
        r_all = a1[both] / a0[both] - 1
        r_all = np.clip(r_all, -0.3, 0.3)
        return a1[j] / a0[j] - 1, float(np.mean(r_all))

    if a.shift:
        # Plasebo: her haberi ayni hissede, ayni saatte, N islem gunu oncesine tasi
        dix = np.searchsorted(day_index, ev["published_at"].dt.normalize().to_numpy())
        tod = ev["published_at"] - ev["published_at"].dt.normalize()
        tgt = [day_index[k - a.shift] if a.shift <= k < len(day_index) else pd.NaT for k in dix]
        ev["published_at"] = pd.to_datetime(tgt) + tod
        ev = ev[ev["published_at"].notna()]

    rows = []
    for r in ev.itertuples(index=False):
        j = cols.get(r.ticker)
        if j is None:
            continue
        pub = r.published_at
        d0 = pub.normalize()
        di = int(np.searchsorted(day_index, d0))
        rec = {"kap_id": r.kap_id}
        same_day = di < len(day_index) and day_index[di] == d0
        bars = days.iloc[di] if same_day else None
        in_session = False
        if same_day and len(bars) >= 2:
            for k, b in enumerate(bars[:-1]):            # son dilim (kapanis) haric
                if b <= pub < b + pd.Timedelta(hours=1):
                    in_session, kbar = True, k
                    break
            if pub < bars[0]:                            # acilistan once
                pass
        if in_session:
            if di == 0 or di + 2 >= len(day_index):
                continue
            prev_close = (days.iloc[di - 1][-1], "c")
            kb = bars[kbar]
            pts = {"pre_same_day": (prev_close, (kb, "o")),
                   "news_hour": ((kb, "o"), (kb, "c")),
                   "rest_day": ((kb, "c"), (bars[-1], "c")),
                   "to_d2": ((kb, "c"), (days.iloc[di + 2][-1], "c"))}
            rec["case"] = "seans_ici"
            rec["news_bar_local"] = kb
        else:
            # olay gunu: yayin aninda veya sonra acilan ilk gun
            ei = di if (same_day and pub < days.iloc[di][0]) else di + (1 if same_day else 0)
            if ei == 0 or ei + 2 >= len(day_index):
                continue
            eb = days.iloc[ei]
            prev_close = (days.iloc[ei - 1][-1], "c")
            pts = {"gap": (prev_close, (eb[0], "o")),
                   "first_hour": ((eb[0], "o"), (eb[0], "c")),
                   "rest_day": ((eb[0], "c"), (eb[-1], "c")),
                   "to_d2": ((eb[0], "c"), (days.iloc[ei + 2][-1], "c"))}
            rec["case"] = "seans_disi"
        beta = r.beta if np.isfinite(r.beta) else 1.0
        ok = True
        for name, (p0, p1) in pts.items():
            if p0[0] not in tpos or p1[0] not in tpos:
                ok = False
                break
            rs, rm = seg(j, p0, p1)
            rec[name] = rs - beta * rm if np.isfinite(rs) else np.nan
            rec[name + "_raw"] = rs
        if ok:
            rows.append(rec)

    res = pd.DataFrame(rows)
    res.to_csv(out / ("intraday_events.csv" if not a.shift else f"intraday_placebo_{a.shift}.csv"), index=False)
    print(f"{len(res)} haber parcalandi; {res.case.value_counts().to_dict()}")


if __name__ == "__main__":
    main()
