"""
Her KAP haberi icin fiyat tepkisi (Adim 3)

Girdi : events.csv (Adim 1), prices.csv (Adim 2)
Cikti : event_returns.csv  -> her haber icin anormal getiriler ve kalite bayraklari

Yontem (klasik olay calismasi / event study):
  1. Olay gunu (gun 0): Fiyatin habere tepki verebilecegi ilk islem gunu.
       - Islem gununde 18:00'den once yayinlanan haber -> ayni gun
       - 18:00 ve sonrasi, ya da tatil / hafta sonu   -> sonraki islem gunu
  2. Normal getiri: beta x endeks (XU100) getirisi. Beta, olaydan once [-260, -21]
     islem gunleri arasinda tahmin edilir. En az 120 gun veri yoksa beta = 1 alinir.
     Alfa (sabit terim) KULLANILMAZ: yuksek enflasyon ve endekse giris secilimi yuzunden
     gecmis yilin alfasi yapay olarak yuksek (ortalama gunluk +%0,07) ve her olaya sahte
     bir negatif kayma ekliyordu. Alfa yine de kayit icin 'alpha' kolonunda tutulur.
  3. Anormal getiri (AR) = gercek getiri - normal getiri.
     CAR = belirli bir penceredeki AR'larin toplami.
  4. Pencereler:
       car_m20_m1 : haberden onceki 20 islem gunu  (sizinti / fiyatlanma)
       car_m5_m1  : haberden onceki 5 islem gunu
       ar_0       : haber gunu
       car_0_2    : haber gunu ve sonraki 2 gun (ilk tepki; tavan/taban yayilmasi dahil)
       car_p3_p20 : 3. gunden 20. gune (haber sonrasi devam ya da geri donus)
  5. Anormal hacim: [0, +2] ortalama log hacmi eksi [-60, -21] ortalama log hacmi.

Kalite bayraklari:
  has_price          : hisse icin fiyat verisi var mi
  window_complete    : [-20, +20] penceresinin tamami veride var mi
  window_has_suspect : pencerede %25'ten buyuk supheli bir gun var mi (veri hatasi)
  model              : market_model ya da market_adjusted
  n_other_events_m20_p20 : ayni hissede pencere icinde baska (ilk-grup) haber sayisi.
                           Cok olursa tepki karisir.

Kullanim:
    python build_returns.py --events cikti_tum/events.csv --prices cikti_fiyat/prices.csv --out cikti_getiri
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

BENCH = "XU100"
EST_START, EST_END, EST_MIN = -260, -21, 120
PRE, POST = 20, 20
CLOSE_HHMM = 18 * 60

WINDOWS = {
    "car_m20_m1": (-20, -1),
    "car_m5_m1": (-5, -1),
    "ar_0": (0, 0),
    "car_0_1": (0, 1),
    "car_0_2": (0, 2),
    "car_p3_p20": (3, 20),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", required=True)
    ap.add_argument("--prices", required=True)
    ap.add_argument("--out", default="cikti_getiri")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    ev = pd.read_csv(a.events, parse_dates=["published_at"], low_memory=False)
    px = pd.read_csv(a.prices, parse_dates=["date"])

    # --- Islem takvimi: XU100'un islem gordugu gunler, EKSI veri saglayicisinin
    # neredeyse hic hisse icin veri vermedigi gunler (ornegin 05-12.03.2025).
    # Bu gunler takvimden cikarilinca hem hisse hem endeks getirisi ayni cok
    # gunluk donemi kapsar ve karsilastirma tutarli kalir.
    stocks = px[px.kind == "stock"]
    full_cal = pd.DatetimeIndex(sorted(px.loc[px.ticker == BENCH, "date"].unique()))
    n_per_day = stocks.groupby("date").size().reindex(full_cal).fillna(0)
    typical = n_per_day.rolling(41, center=True, min_periods=5).median()
    gap_days = full_cal[(n_per_day < 0.2 * typical).to_numpy()]
    cal = full_cal.difference(gap_days)
    after_gap = pd.Series(False, index=cal)
    for g in gap_days:
        nxt = cal.searchsorted(g)
        if nxt < len(cal):
            after_gap.iloc[nxt] = True
    pd.Series(gap_days, name="gap_day").to_csv(out / "removed_gap_days.csv", index=False)
    print(f"Takvimden cikarilan toplu veri boslugu gunu: {len(gap_days)} -> {[d.date().isoformat() for d in gap_days if d.year >= 2016]}")

    # --- Getiri ve hacim matrisleri (gun x hisse)
    close = stocks.pivot(index="date", columns="ticker", values="close").reindex(cal)
    vol = stocks.pivot(index="date", columns="ticker", values="volume").reindex(cal)
    ret = close.pct_change(fill_method=None)
    # Supheli gun: tek islem gununde %25'ten buyuk hareket (fiyat limiti nedeniyle
    # normalde olmaz). Toplu bosluktan hemen sonraki gun cok gunluk getiri oldugu icin sayilmaz.
    susp = (ret.abs() > 0.25) & ~after_gap.to_numpy()[:, None]
    logv = np.log(vol.where(vol > 0))
    mret = px[px.ticker == BENCH].set_index("date")["close"].reindex(cal).pct_change().to_numpy()

    tick_idx = {t: i for i, t in enumerate(close.columns)}
    R, LV, S = ret.to_numpy(), logv.to_numpy(), susp.to_numpy()

    # --- Olay gunu
    pub = ev["published_at"]
    pub_day = pub.dt.normalize()
    after_close = (pub.dt.hour * 60 + pub.dt.minute) >= CLOSE_HHMM
    pos = cal.searchsorted(pub_day, side="left")                 # ilk islem gunu >= yayin gunu
    is_trading = (pos < len(cal)) & (cal[np.minimum(pos, len(cal) - 1)] == pub_day)
    pos = np.where(is_trading & after_close, pos + 1, pos)       # kapanistan sonra -> ertesi islem gunu
    ev["event_pos"] = pos
    ev["event_day"] = [cal[p] if p < len(cal) else pd.NaT for p in pos]

    # Ayni hissede pencerede baska haber var mi (sadece grup ilk haberleri sayilir)
    firsts = ev[ev["is_first_in_group"]].groupby("ticker")["event_pos"].apply(np.sort).to_dict()

    rows = []
    for i, r in enumerate(ev.itertuples(index=False)):
        rec = {"kap_id": r.kap_id, "event_day": ev.at[i, "event_day"]}
        j = tick_idx.get(r.ticker)
        p = ev.at[i, "event_pos"]
        rec["has_price"] = j is not None
        if j is None or p - PRE < 0 or p + POST >= len(cal):
            rec["window_complete"] = False
            rows.append(rec)
            continue

        y = R[:, j]
        # Normal getiri modeli
        e0, e1 = max(p + EST_START, 1), p + EST_END
        ye, xe = y[e0:e1 + 1], mret[e0:e1 + 1]
        ok = ~np.isnan(ye) & ~np.isnan(xe) & ~S[e0:e1 + 1, j]
        if ok.sum() >= EST_MIN:
            beta, alpha = np.polyfit(xe[ok], ye[ok], 1)
            resid_sd = np.std(ye[ok] - (alpha + beta * xe[ok]), ddof=2)
            rec["model"] = "market_model"
        else:
            alpha, beta = 0.0, 1.0
            resid_sd = np.nanstd(y[max(p - 120, 1):p - PRE] - mret[max(p - 120, 1):p - PRE], ddof=1) if p - PRE > 2 else np.nan
            rec["model"] = "market_adjusted"
        rec.update(alpha=alpha, beta=beta, resid_sd=resid_sd, n_est_days=int(ok.sum()))

        w = slice(p - PRE, p + POST + 1)
        ar = y[w] - beta * mret[w]  # alfa kullanilmiyor, yukaridaki aciklamaya bakin
        rec["window_complete"] = not np.isnan(ar).any()
        for k in range(-PRE, POST + 1):
            rec[f"d{k:+d}"] = ar[k + PRE]
        rec["window_has_suspect"] = bool(S[w, j].any())
        rec["n_missing_days"] = int(np.isnan(ar).sum())
        for name, (lo, hi) in WINDOWS.items():
            seg = ar[lo + PRE:hi + PRE + 1]
            rec[name] = np.nan if np.isnan(seg).any() else float(seg.sum())
        rec["raw_ret_0_2"] = float(np.nansum(y[p:p + 3]))
        rec["mkt_ret_0_2"] = float(np.nansum(mret[p:p + 3]))

        lv_now, lv_base = LV[p:p + 3, j], LV[p - 60:p - 20, j]
        rec["abn_log_volume_0_2"] = (np.nanmean(lv_now) - np.nanmean(lv_base)
                                     if np.isfinite(lv_now).any() and np.isfinite(lv_base).sum() >= 20 else np.nan)

        fp = firsts.get(r.ticker, np.array([]))
        n_in = np.searchsorted(fp, p + POST, side="right") - np.searchsorted(fp, p - PRE, side="left")
        rec["n_other_events_m20_p20"] = int(n_in - (1 if r.is_first_in_group else 0))
        rows.append(rec)

    res = pd.DataFrame(rows)
    res["usable"] = (res["has_price"] & res["window_complete"].fillna(False)
                     & ~res["window_has_suspect"].fillna(False).astype(bool))
    path_cols = [c for c in res.columns if c.startswith("d+") or c.startswith("d-")]
    res[["kap_id"] + path_cols].to_csv(out / "event_ar_path.csv", index=False)
    res.drop(columns=path_cols).to_csv(out / "event_returns.csv", index=False)
    print(f"{len(res)} haber; fiyati olan {res.has_price.sum()}, "
          f"penceresi tam {res.window_complete.fillna(False).sum()}, kullanilabilir {res.usable.sum()}")


if __name__ == "__main__":
    main()
