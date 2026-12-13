"""
Fiyat verisini birlestirir (Adim 2a)

Girdi: Her hisse / endeks icin ayri CSV (Date,Open,High,Low,Close,Volume).
       Dosya adi: <KOD>_TI_prices.csv (hisse) veya <KOD>_Index_prices.csv (endeks).
       Ayni kodun "(1)" ekli kopyalari olabilir.
Cikti: prices.csv  -> ticker, kind, date, open, high, low, close, volume
       price_report.csv -> kod bazinda kapsam ve kopya catisma raporu

Kullanim:
    python build_prices.py --src Price_Data --out cikti_fiyat
"""
import argparse
import os
import re
from pathlib import Path

import pandas as pd

NAME_RE = re.compile(r"^(?P<code>[A-Z0-9]+)_(?P<kind>TI|Index)_prices(?: \((?P<copy>\d+)\))?\.csv$")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", default="cikti_fiyat")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    files, skipped = [], []
    for f in sorted(Path(a.src).glob("*.csv")):
        m = NAME_RE.match(f.name)
        if not m:
            skipped.append(f.name)
            continue
        files.append((m["code"], "stock" if m["kind"] == "TI" else "index", f, os.path.getmtime(f)))

    parts = []
    for code, kind, f, mtime in files:
        df = pd.read_csv(f)
        df.columns = [c.strip().lower() for c in df.columns]
        df["date"] = pd.to_datetime(df["date"]).dt.normalize()
        df["ticker"], df["kind"], df["_file"], df["_mtime"] = code, kind, f.name, mtime
        parts.append(df)
    allp = pd.concat(parts, ignore_index=True)

    # Kopyalar arasinda ayni gun icin farkli kapanis var mi?
    dup = allp[allp.duplicated(["ticker", "date"], keep=False)]
    conflicts = (dup.groupby(["ticker", "date"])["close"]
                    .agg(lambda s: s.max() / s.min() - 1 if s.min() > 0 else float("nan")))
    conflict_by_ticker = conflicts[conflicts.abs() > 0.001].groupby(level=0).size()

    # Ayni kod + ayni gun -> en yeni dosyadaki satir kalir
    prices = (allp.sort_values(["ticker", "date", "_mtime"])
                  .drop_duplicates(["ticker", "date"], keep="last")
                  .drop(columns=["_file", "_mtime"])
                  .reset_index(drop=True))
    prices = prices[["ticker", "kind", "date", "open", "high", "low", "close", "volume"]].copy()

    # Kalite kontrolleri
    prices["ret"] = prices.groupby("ticker")["close"].pct_change()
    rep = prices.groupby(["ticker", "kind"]).agg(
        first_date=("date", "min"), last_date=("date", "max"), n_days=("date", "size"),
        n_zero_or_neg_close=("close", lambda s: int((s <= 0).sum())),
        n_moves_over_25pct=("ret", lambda s: int((s.abs() > 0.25).sum())),
    ).reset_index()
    rep["copy_files"] = rep["ticker"].map(pd.Series([c for c, *_ in files]).value_counts()).fillna(0).astype(int)
    rep["copy_conflict_days"] = rep["ticker"].map(conflict_by_ticker).fillna(0).astype(int)
    # BIST'te gunluk fiyat limiti nedeniyle %25'i asan tek gunluk hareket normalde olmaz:
    # ya veri hatasi ya da duzeltilmemis bir sermaye islemi. Bu gunleri isaretliyoruz;
    # olay analizinde bu gunlere denk gelen pencereler disarida birakilacak.
    prices["is_suspect"] = (prices["kind"] == "stock") & (prices["ret"].abs() > 0.25)
    prices = prices.drop(columns="ret")

    prices.to_csv(out / "prices.csv", index=False)
    rep.to_csv(out / "price_report.csv", index=False, encoding="utf-8-sig")
    print(f"{len(files)} dosya, {len(skipped)} atlandi {skipped[:5]}; "
          f"{len(allp)} satir -> {len(prices)} satir; {rep.ticker.nunique()} kod")


if __name__ == "__main__":
    main()
