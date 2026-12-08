"""Real CDX trades from the DTCC public swap data repository (CFTC Part 43 tape).

DTCC Data Repository publishes every reportable US swap trade, anonymised, the
same day. The daily "cumulative CREDITS" report includes on-the-run CDX IG and
HY index trades with their traded level and the upfront cash that changed
hands, and index options with strikes and premiums.

    python pipeline/dtcc.py fetch [YYYY-MM-DD ...]   download, parse, append to data/cdx_daily.csv
    python pipeline/dtcc.py parse FILE.zip|FILE.csv   parse a downloaded report (e.g. from the DTCC site)

Per day and index it records the notional-weighted average level of new
trades in the most-traded 5y maturity (the on-the-run series), HY prices
converted to quoted spreads through the ISDA engine, trade counts and
notional, and a check of the engine against the market: the upfront cash the
engine computes from each IG trade's quoted spread versus the cash actually
reported for that trade. Raw reports are not stored, only the daily summary.

Conventions found in the tape (2026 format): IG trades carry the quoted spread
as a decimal (0.0060 = 60bp, notation 3); HY trades carry the price either as
a decimal that is price / 10,000 (0.010528 = 105.28, notation 3) or in points
(notation 1); "Other payment amount" is the unsigned cash at settlement (upfront less the
accrued coupon); notionals above the dissemination cap end in "+".
"""
from __future__ import annotations

import io
import json
import pathlib
import sys
import zipfile
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from creditengine import cds as C  # noqa: E402
from creditengine import live  # noqa: E402

OUT = ROOT / "data" / "cdx_daily.csv"
OPT_OUT = ROOT / "data" / "cdx_options_daily.csv"
INDICES = {"CDX.NA.IG": {"coupon": 0.01, "recovery": 0.4}, "CDX.NA.HY": {"coupon": 0.05, "recovery": 0.3}}
URLS = [
    "https://pddata.dtcc.com/ppd/api/report/cumulative/cftc/CFTC_CUMULATIVE_CREDITS_{d}.zip",
    "https://kgc0418-tdw-data-0.s3.amazonaws.com/cftc/eod/CFTC_CUMULATIVE_CREDITS_{d}.zip",
]


# ------------------------------------------------------------------ parsing ----

def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.astype(str).str.replace(r"[,+]", "", regex=True), errors="coerce")


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """New, live trades only: drop errors, cancellations and amendments, and any
    original trade later reported as an error or correction."""
    killed = set(df.loc[df["Action type"].isin(["EROR", "CORR"]), "Dissemination Identifier"].dropna()) | \
        set(df.loc[df["Action type"].isin(["EROR", "CORR"]), "Original Dissemination Identifier"].dropna())
    keep = (df["Action type"] == "NEWT") & (df["Event type"] == "TRAD") & ~df["Dissemination Identifier"].isin(killed)
    out = df.loc[keep].copy()
    out["notional"] = _num(out["Notional amount-Leg 1"])
    out["capped"] = out["Notional amount-Leg 1"].astype(str).str.endswith("+")
    out["cash"] = pd.to_numeric(out["Other payment amount"], errors="coerce")
    out["level"] = pd.to_numeric(out["Spread-Leg 1"], errors="coerce")
    out["notation"] = pd.to_numeric(out["Spread notation-Leg 1"], errors="coerce")
    out["coupon"] = pd.to_numeric(out["Fixed rate-Leg 1"], errors="coerce")
    out["ts"] = pd.to_datetime(out["Execution Timestamp"], utc=True, errors="coerce")
    return out


def index_trades(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """On-the-run 5y trades in one index: the maturity with most notional, standard coupon."""
    spec = INDICES[name]
    x = df[(df["UPI Underlier Name"] == name) & (df["Notional currency-Leg 1"] == "USD")
           & np.isclose(df["coupon"], spec["coupon"]) & df["level"].notna() & (df["notional"] > 0)]
    if x.empty:
        return x
    mat = x.groupby("Expiration Date")["notional"].sum().idxmax()
    x = x[x["Expiration Date"] == mat].copy()
    if name == "CDX.NA.IG":
        x["spread_bp"] = x["level"] * 1e4          # decimal spread
        x = x[(x["notation"] == 3) & x["spread_bp"].between(5, 1000)]
    else:
        # notation 1: points (105.28); notation 3: decimal, which the tape writes as price / 10,000
        # (0.010528 = 105.28), confirmed by the reported cash = (price - 100)% + accrued
        # a minority are quoted as a spread instead (0.0370 = 370bp): converted to a price by the engine
        v = np.where(x["notation"] == 1, x["level"], x["level"] * 1e4)
        x["quoted_as_spread"] = (x["notation"] == 3) & (v > 150) & (v < 3000)
        if x["quoted_as_spread"].any():
            td = x["ts"].dt.date.iloc[0]
            mat = date.fromisoformat(str(x["Expiration Date"].iloc[0]))
            for i in x.index[x["quoted_as_spread"]]:
                up = C.quoted_spread_to_upfront(td, mat, x.at[i, "level"], spec["coupon"], _YC[0], spec["recovery"])
                v[x.index.get_loc(i)] = 100 - up * 100
        x["price"] = v
        x = x[x["price"].between(50, 130)]
    return x


_YC: list = [None]   # curve for spread-quoted HY trades, set by summarise


def summarise(raw: pd.DataFrame, trade_date: date, yc) -> tuple[list[dict], dict]:
    _YC[0] = yc
    df = clean(raw)
    rows = []
    for name, spec in INDICES.items():
        x = index_trades(df, name)
        if x.empty:
            continue
        mat = date.fromisoformat(str(x["Expiration Date"].iloc[0]))
        w = x["notional"]
        rec = {"date": trade_date.isoformat(), "index": name, "maturity": mat.isoformat(), "trades": int(len(x)),
               "notional_mm": round(float(w.sum()) / 1e6, 1), "capped_trades": int(x["capped"].sum())}
        cds = C.CDS(trade_date, mat, spec["coupon"], spec["recovery"])
        acc = cds.coupon * cds.accrued_days() / 360
        if name == "CDX.NA.IG":
            s = float(np.average(x["spread_bp"], weights=w))
            rec.update(level=round(s, 3), level_unit="bp", spread_bp=round(s, 3),
                       low=round(float(x["spread_bp"].min()), 3), high=round(float(x["spread_bp"].max()), 3))
            # engine vs market: cash at settlement implied by each trade's quoted spread
            chk = x.dropna(subset=["cash"])
            chk = chk[~chk["capped"]].head(200)
            diffs = []
            for _, t in chk.iterrows():
                up = C.quoted_spread_to_upfront(trade_date, mat, t["spread_bp"] / 1e4, spec["coupon"], yc, spec["recovery"])
                diffs.append(abs(abs(up - acc) - t["cash"] / t["notional"]) * 1e4)   # bp of notional
            if diffs:
                rec.update(cash_check_trades=len(diffs), cash_check_median_bp=round(float(np.median(diffs)), 3),
                           cash_check_max_bp=round(float(np.max(diffs)), 3))
        else:
            p = float(np.average(x["price"], weights=w))
            s = C.upfront_to_quoted_spread(trade_date, mat, (100 - p) / 100, spec["coupon"], yc, spec["recovery"]) * 1e4
            rec.update(level=round(p, 4), level_unit="price", price=round(p, 4), spread_bp=round(float(s), 2),
                       low=round(float(x["price"].min()), 4), high=round(float(x["price"].max()), 4))
            rec["quoted_as_spread"] = int(x["quoted_as_spread"].sum())
            chk = x.dropna(subset=["cash"])
            chk = chk[~chk["capped"] & ~chk["quoted_as_spread"]].head(200)
            if len(chk):
                d = np.abs(np.abs((100 - chk["price"]) / 100 - acc) - chk["cash"] / chk["notional"]) * 1e4
                rec.update(cash_check_trades=int(len(d)), cash_check_median_bp=round(float(d.median()), 3),
                           cash_check_max_bp=round(float(d.max()), 3))
        rows.append(rec)
    # index options (swaptions): flow only; the tape does not reliably say payer or receiver
    o = df[df["UPI FISN"].astype(str).str.contains("Idx Swt|Cr Op Swps", regex=True)]
    o = o[o["Notional currency-Leg 1"] == "USD"]
    strike = pd.to_numeric(o["Strike Price"], errors="coerce")
    sn = pd.to_numeric(o["Strike price notation"], errors="coerce")
    # plausible strikes only: the tape has occasional mis-keyed strikes (e.g. 650,000bp)
    ig = o[(sn == 3) & np.isclose(o["coupon"], 0.01) & (strike * 1e4).between(20, 300)]
    hy = o[(sn == 1) & np.isclose(o["coupon"], 0.05) & strike.between(80, 115)]
    opts = {"date": trade_date.isoformat(),
            "ig_option_trades": int(len(ig)), "ig_option_notional_mm": round(float(ig["notional"].sum()) / 1e6, 1),
            "ig_strikes_bp": sorted({round(float(k) * 1e4, 1) for k in strike[ig.index].dropna()}),
            "hy_option_trades": int(len(hy)), "hy_option_notional_mm": round(float(hy["notional"].sum()) / 1e6, 1),
            "hy_strikes_px": sorted({round(float(k), 2) for k in strike[hy.index].dropna()})}
    return rows, opts


# ---------------------------------------------------------------- I/O glue ----

def read_report(path_or_bytes) -> pd.DataFrame:
    if isinstance(path_or_bytes, (bytes, bytearray)):
        z = zipfile.ZipFile(io.BytesIO(path_or_bytes))
        return pd.read_csv(z.open(z.namelist()[0]), low_memory=False)
    p = pathlib.Path(path_or_bytes)
    if p.suffix == ".zip":
        z = zipfile.ZipFile(p)
        return pd.read_csv(z.open(z.namelist()[0]), low_memory=False)
    return pd.read_csv(p, low_memory=False)


def curve_for(d: date):
    fred = pd.read_csv(ROOT / "data" / "fred.csv", parse_dates=["date"]).set_index("date")
    row = fred[fred.index <= pd.Timestamp(d)].dropna(subset=["ust_5y"]).iloc[-1]
    return live.treasury_curve(d, {k: (None if pd.isna(v) else float(v)) for k, v in row.items()})


def store(rows: list[dict], opts: dict) -> None:
    new = pd.DataFrame(rows)
    if OUT.exists():
        old = pd.read_csv(OUT)
        new = pd.concat([old[~old["date"].isin(new["date"])], new], ignore_index=True)
    new.sort_values(["date", "index"]).to_csv(OUT, index=False)
    o = pd.DataFrame([{**opts, "ig_strikes_bp": json.dumps(opts["ig_strikes_bp"]),
                       "hy_strikes_px": json.dumps(opts["hy_strikes_px"])}])
    if OPT_OUT.exists():
        old = pd.read_csv(OPT_OUT)
        o = pd.concat([old[old["date"] != opts["date"]], o], ignore_index=True)
    o.sort_values("date").to_csv(OPT_OUT, index=False)


def process(raw: pd.DataFrame, d: date) -> list[dict]:
    rows, opts = summarise(raw, d, curve_for(d))
    if rows:
        store(rows, opts)
    return rows


def fetch(d: date) -> bytes | None:
    import urllib.request
    tag = d.strftime("%Y_%m_%d")
    for u in URLS:
        try:
            req = urllib.request.Request(u.format(d=tag), headers={"User-Agent": "Mozilla/5.0 (research; github.com/SachinMS206)"})
            with urllib.request.urlopen(req, timeout=60) as r:
                b = r.read()
            if b[:2] == b"PK":
                return b
        except Exception as e:  # noqa: BLE001
            print(f"  {u.format(d=tag)}: {e}")
    return None


def main(argv: list[str]) -> None:
    cmd = argv[0] if argv else "fetch"
    if cmd == "parse":
        p = pathlib.Path(argv[1])
        stem = p.stem.split("CREDITS_")[-1][:10]
        d = datetime.strptime(stem, "%Y_%m_%d").date()
        print(json.dumps(process(read_report(p), d), indent=1))
        return
    days = [date.fromisoformat(a) for a in argv[1:]]
    if not days:   # default: the last 5 business days not already stored
        have = set(pd.read_csv(OUT)["date"]) if OUT.exists() else set()
        d = date.today() - timedelta(days=1)
        while len(days) < 5:
            if d.weekday() < 5 and d.isoformat() not in have:
                days.append(d)
            d -= timedelta(days=1)
    for d in sorted(days):
        b = fetch(d)
        if b is None:
            print(f"{d}: no report")
            continue
        rows = process(read_report(b), d)
        print(d, [(r["index"], r["level"], r["trades"]) for r in rows])


if __name__ == "__main__":
    main(sys.argv[1:])
