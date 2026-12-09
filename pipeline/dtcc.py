"""Real CDX trades from the DTCC public swap data repository (CFTC Part 43 tape).

DTCC Data Repository publishes every reportable US swap trade, anonymised, the
same day. The daily "cumulative CREDITS" report includes on-the-run CDX IG and
HY index trades with their traded level and the upfront cash that changed
hands, and index options with strikes and premiums.

    python pipeline/dtcc.py fetch [YYYY-MM-DD ...]   download, parse, append to data/cdx_daily.csv
    python pipeline/dtcc.py parse FILE.zip|FILE.csv   parse a downloaded report (e.g. from the DTCC site)
    python pipeline/dtcc.py intraday [YYYY-MM-DD]     today's CDX levels so far from the ~20-second slice
                                                      reports -> data/cdx_intraday.json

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
import shutil
import sys
import zipfile
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from creditengine import cds as C  # noqa: E402
from creditengine import live  # noqa: E402

OUT = ROOT / "data" / "cdx_daily.csv"
OPT_OUT = ROOT / "data" / "cdx_options_daily.csv"
VOL_OUT = ROOT / "data" / "cdx_option_vols.csv"
SOFR_OUT = ROOT / "data" / "sofr_curve.csv"
SOFR_TENORS_M = [1, 2, 3, 4, 6, 9, 12, 24, 36, 48, 60, 72, 84, 96, 108, 120, 144, 180, 240, 300, 360, 480, 600]
TRADES_DIR = ROOT / "data" / "cdx_trades"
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


# ------------------------------------------------------- per-trade records ----

def trade_records(df: pd.DataFrame, trade_date: date) -> pd.DataFrame:
    """Compact per-trade records for every CDX IG/HY index trade (all maturities),
    for microstructure and roll studies. Levels in the tape's own units, decoded."""
    out = []
    for name, spec in INDICES.items():
        x = df[(df["UPI Underlier Name"] == name) & (df["Notional currency-Leg 1"] == "USD")
               & np.isclose(df["coupon"], spec["coupon"]) & df["level"].notna() & (df["notional"] > 0)].copy()
        if x.empty:
            continue
        if name == "CDX.NA.IG":
            x = x[(x["notation"] == 3) & (x["level"] * 1e4).between(5, 1000)]
            x["spread_bp"] = x["level"] * 1e4
            x["price"] = np.nan
        else:
            v = np.where(x["notation"] == 1, x["level"], x["level"] * 1e4)
            x["price"] = v
            x = x[x["price"].between(50, 130)]
            x["spread_bp"] = np.nan
        x["index"] = name
        out.append(x)
    if not out:
        return pd.DataFrame()
    x = pd.concat(out)
    rec = pd.DataFrame({
        "date": trade_date.isoformat(), "ts": x["ts"].dt.strftime("%Y-%m-%dT%H:%M:%SZ"), "index": x["index"],
        "maturity": x["Expiration Date"], "spread_bp": x["spread_bp"].round(4), "price": x["price"].round(4),
        "notional": x["notional"], "capped": x["capped"],
        "cash_frac": (x["cash"] / x["notional"]).round(8),
        "block": x["Block trade election indicator"].astype(str) == "True",
        "platform": x["Platform identifier"], "cleared": x["Cleared"],
        "same_day": x["ts"].dt.date == trade_date})
    return rec.sort_values("ts")


def store_trades(rec: pd.DataFrame, trade_date: date) -> None:
    if rec.empty:
        return
    TRADES_DIR.mkdir(parents=True, exist_ok=True)
    f = TRADES_DIR / f"{trade_date:%Y-%m}.csv.gz"
    if f.exists():
        old = pd.read_csv(f)
        rec = pd.concat([old[old["date"] != trade_date.isoformat()], rec], ignore_index=True)
    rec.sort_values(["date", "ts"]).to_csv(f, index=False, compression="gzip")


# ------------------------------------------ single-name CDS (SEC tape) ----

def norm_name(s: str) -> str:
    """Normalise a reference-entity name: 'Alphabet Inc.' and 'ALPHABET INC' -> 'ALPHABET'."""
    import re
    s = str(s).upper().replace(";", " ").replace(",", " ")
    s = re.sub(r"[^A-Z0-9 &]", " ", s)
    s = re.sub(r"\b(INC|INCORPORATED|CORP|CORPORATION|CO|COMPANY|LLC|LTD|PLC|SA|AG|NV|THE|GROUP|HOLDINGS)\b", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def sn_records(raw: pd.DataFrame, trade_date: date) -> pd.DataFrame:
    """Compact records of USD single-name CDS trades at standard coupons (100/500bp).

    Keeps the quoted spread where the tape gives one, and the unsigned cash at
    settlement otherwise (its sign is resolved later against quoted trades on
    the same name). Rows without a usable entity name (ISIN-only, baskets) are dropped.
    """
    df = clean(raw)
    x = df[df["UPI FISN"].astype(str).str.contains(r"CDS (?:Corp|Sov) SN", regex=True)
           & (df["Notional currency-Leg 1"] == "USD") & (df["notional"] > 0)].copy()
    x = x[x["coupon"].round(4).isin([0.01, 0.05])]
    name = x["Underlying Asset Name"].astype(str)
    x = x[name.notna() & ~name.str.fullmatch(r"(nan|[A-Z]{2}[A-Z0-9]{9}\d|Basket.*|No name obtainable)", case=False)]
    x["entity"] = x["Underlying Asset Name"].map(norm_name)
    x = x[x["entity"].str.len() >= 3]
    sp = np.where(x["notation"] == 3, x["level"] * 1e4, np.where(x["notation"] == 4, x["level"], np.nan))
    sp = np.where((sp > 1) & (sp < 5000), sp, np.nan)
    rec = pd.DataFrame({
        "date": trade_date.isoformat(), "ts": x["ts"].dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "entity": x["entity"], "name_raw": x["Underlying Asset Name"], "sector": np.where(
            x["UPI FISN"].astype(str).str.contains("Sov"), "sovereign", "corporate"),
        "maturity": x["Expiration Date"], "coupon_bp": (x["coupon"] * 1e4).round(0).astype(int),
        "spread_bp": np.round(sp, 3), "cash_frac": (x["cash"] / x["notional"]).round(8),
        "notional": x["notional"], "capped": x["capped"], "same_day": x["ts"].dt.date == trade_date}).sort_values("ts")
    return rec[rec["spread_bp"].notna() | rec["cash_frac"].notna()]


def store_sn(rec: pd.DataFrame, trade_date: date) -> None:
    if rec.empty:
        return
    SN_DIR.mkdir(parents=True, exist_ok=True)
    f = SN_DIR / f"{trade_date:%Y-%m}.csv.gz"
    if f.exists():
        old = pd.read_csv(f)
        rec = pd.concat([old[old["date"] != trade_date.isoformat()], rec], ignore_index=True)
    rec.sort_values(["date", "ts"]).to_csv(f, index=False, compression="gzip")


# ------------------------------------------------- SOFR curve from swaps ----

def sofr_par_rates(raw: pd.DataFrame, trade_date: date) -> pd.DataFrame:
    """Par SOFR OIS rates by tenor from the day's reported spot-starting swaps.

    Keeps new, live USD SOFR OIS trades that start on the spot date (T+2 New
    York business days), so forward-starting, IMM-dated and off-market
    (fee-carrying) trades are excluded; tenors are snapped to standard ones
    and the median fixed rate is taken per tenor, which makes the curve robust
    to the occasional mis-keyed or off-market print.
    """
    from creditengine import dates as D
    df = clean(raw)
    spot = D.add_business_days(trade_date, 2)
    x = df[(df["UPI FISN"].astype(str) == "NA/Swap OIS USD")
           & (df["UPI Underlier Name"].astype(str) == "USD-SOFR-OIS Compound")
           & (df["Effective Date"].astype(str) == spot.isoformat())
           & (df["ts"].dt.date == trade_date)].copy()
    rate = pd.to_numeric(x["Fixed rate-Leg 1"], errors="coerce").fillna(pd.to_numeric(x["Fixed rate-Leg 2"], errors="coerce"))
    x["rate"] = rate
    x = x[x["rate"].between(-0.01, 0.2) & (x["notional"] > 0)]
    months = (pd.to_datetime(x["Expiration Date"]) - pd.Timestamp(spot)).dt.days / 30.4375
    snap = months.apply(lambda m: min(SOFR_TENORS_M, key=lambda t: abs(t - m)))
    ok = (months - snap).abs() <= np.maximum(0.6, 0.02 * snap)        # within a few days of the tenor
    x = x[ok].assign(tenor_m=snap[ok])
    g = x.groupby("tenor_m")["rate"].agg(["median", "count"]).reset_index()
    g = g[(g["count"] >= 2) | (g["tenor_m"] <= 12)]
    if len(g) >= 3:   # drop a tenor more than 25bp from its neighbours' median (a stray print)
        nb = g["median"].rolling(3, center=True, min_periods=2).median()
        g = g[(g["median"] - nb).abs() <= 0.0025]
    return pd.DataFrame({"date": trade_date.isoformat(), "tenor_m": g["tenor_m"].astype(int),
                         "rate": g["median"].round(6), "trades": g["count"].astype(int)})


def store_sofr(rows: pd.DataFrame, trade_date: date) -> None:
    if rows.empty:
        return
    if SOFR_OUT.exists():
        old = pd.read_csv(SOFR_OUT)
        rows = pd.concat([old[old["date"] != trade_date.isoformat()], rows], ignore_index=True)
    rows.sort_values(["date", "tenor_m"]).to_csv(SOFR_OUT, index=False)


def sofr_curve(d: date, max_age_days: int = 5):
    """Bootstrapped SOFR discount curve from the stored par rates (see creditengine.live.sofr_curve)."""
    out = live.sofr_curve(d, SOFR_OUT, max_age_days)
    return out[0] if out else None


# ----------------------------------------------------- index-option vols ----

def _option_rows(df: pd.DataFrame, trade_date: date) -> pd.DataFrame:
    o = df[df["UPI FISN"].astype(str).str.contains("Idx Swt|Cr Op Swps", regex=True)
           & (df["Notional currency-Leg 1"] == "USD") & ~df["capped"] & (df["ts"].dt.date == trade_date)].copy()
    if o.empty:
        return o
    o["K"] = pd.to_numeric(o["Strike Price"], errors="coerce")
    o["sn"] = pd.to_numeric(o["Strike price notation"], errors="coerce")
    o["premium"] = _num(o["Option Premium Amount"]) / o["notional"]
    exp = pd.to_datetime(o["Expiration Date"], errors="coerce")
    first = pd.to_datetime(o["First exercise date"], errors="coerce")
    und = pd.to_datetime(o["Maturity date of the underlier"], errors="coerce")
    # some reports put the underlying maturity in "Expiration Date"; then the option expiry is the first exercise date
    o["expiry"] = np.where((exp - pd.Timestamp(trade_date)).dt.days > 370, first, exp)
    o["expiry"] = pd.to_datetime(o["expiry"])
    o["underlying_maturity"] = und.fillna(exp.where((exp - pd.Timestamp(trade_date)).dt.days > 370))
    return o


def option_vols(df: pd.DataFrame, trade_date: date, yc, index_trades_by_name: dict) -> pd.DataFrame:
    """Implied Pedersen vols from same-day USD CDX option trades.

    The tape does not reliably say payer or receiver. Each premium is solved
    for both; a trade is kept only if exactly one type can produce its premium
    at a volatility between 5% and 300% (a premium below a payer's intrinsic
    value, for example, must be a receiver). Ambiguous trades are dropped.
    The underlying level is the last index trade at or before the option trade.
    """
    from scipy.optimize import brentq

    from creditengine.index import IndexOption, pedersen_pricer

    o = _option_rows(df, trade_date)
    rows = []
    for _, t in o.iterrows():
        if not (np.isfinite(t["premium"]) and t["premium"] > 0 and pd.notna(t["expiry"])):
            continue
        expiry = t["expiry"].date()
        if not (trade_date < expiry <= trade_date + timedelta(days=370)):
            continue
        name = "CDX.NA.IG" if np.isclose(t["coupon"], 0.01) else "CDX.NA.HY" if np.isclose(t["coupon"], 0.05) else None
        if name is None:
            continue
        spec = INDICES[name]
        strike_spread, strike_up, strike_px = None, None, None
        if name == "CDX.NA.IG":
            if t["sn"] == 3 and 0.002 < t["K"] < 0.03:
                strike_spread = float(t["K"])
            elif t["sn"] == 1 and 20 < t["K"] < 300:
                strike_spread = float(t["K"]) / 1e4
        else:
            px = t["K"] if t["sn"] == 1 else t["K"] * 1e4 if t["sn"] == 3 else np.nan
            if 80 < px < 115:
                strike_px, strike_up = float(px), (100 - float(px)) / 100
        if strike_spread is None and strike_up is None:
            continue
        x = index_trades_by_name.get(name)
        if x is None or x.empty:
            continue
        prior = x[x["ts"] <= t["ts"]]
        u = (prior if len(prior) else x).sort_values("ts").iloc[-1 if len(prior) else 0]
        mat = date.fromisoformat(str(u["Expiration Date"]))
        if name == "CDX.NA.IG":
            s = float(u["spread_bp"]) / 1e4
        else:
            s = C.upfront_to_quoted_spread(trade_date, mat, (100 - float(u["price"])) / 100, spec["coupon"], yc, spec["recovery"])
        opt = IndexOption(trade_date, expiry, mat, strike_spread if strike_spread is not None else s,
                          spec["coupon"], spec["recovery"])
        price = pedersen_pricer(opt, yc, s, strike_upfront=strike_up)
        lo, hi, prem = 0.05, 3.0, float(t["premium"])
        fits = {}
        for kind in ("payer", "receiver"):
            f = lambda v, k=kind, pr=price, pm=prem: getattr(pr(v), k) - pm
            a, b = f(lo), f(hi)
            if a < 0 < b:
                fits[kind] = brentq(f, lo, hi, xtol=1e-8)
        if len(fits) != 1:
            continue
        kind, vol = next(iter(fits.items()))
        T = (expiry - trade_date).days / 365.0
        if name == "CDX.NA.IG":
            mny = strike_spread / s
        else:   # express HY moneyness in spread terms: strike price -> spread at the same maturity
            ks = C.upfront_to_quoted_spread(trade_date, mat, strike_up, spec["coupon"], yc, spec["recovery"])
            mny = ks / s
        rows.append({"date": trade_date.isoformat(), "ts": t["ts"].strftime("%Y-%m-%dT%H:%M:%SZ"), "index": name,
                     "expiry": expiry.isoformat(), "T_years": round(T, 4), "type": kind,
                     "strike_bp": round(strike_spread * 1e4, 3) if strike_spread is not None else None,
                     "strike_px": strike_px, "underlying_bp": round(s * 1e4, 3),
                     "moneyness": round(float(mny), 4), "premium_bp": round(prem * 1e4, 3),
                     "notional_mm": round(float(t["notional"]) / 1e6, 1), "vol": round(float(vol), 4)})
    return pd.DataFrame(rows)


def store_vols(v: pd.DataFrame, trade_date: date) -> None:
    if v.empty:
        return
    if VOL_OUT.exists():
        old = pd.read_csv(VOL_OUT)
        v = pd.concat([old[old["date"] != trade_date.isoformat()], v], ignore_index=True)
    v.sort_values(["date", "index", "expiry", "moneyness"]).to_csv(VOL_OUT, index=False)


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


def curve_for(d: date, prefer_sofr: bool = True):
    """SOFR OIS curve built from that day's reported swaps when available (the
    market's discount curve for cleared CDS), otherwise Treasuries."""
    if prefer_sofr:
        yc = sofr_curve(d)
        if yc is not None:
            return yc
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
    yc = curve_for(d)
    rows, opts = summarise(raw, d, yc)
    if rows:
        store(rows, opts)
    c = clean(raw)
    store_trades(trade_records(c, d), d)
    try:
        store_vols(option_vols(c, d, yc, {n: index_trades(c, n) for n in INDICES}), d)
    except Exception as e:  # noqa: BLE001  (vols are a by-product; never block the levels)
        print(f"  option vols failed on {d}: {e}")
    return rows


SEC_URLS = [
    "https://pddata.dtcc.com/ppd/api/report/cumulative/sec/SEC_CUMULATIVE_CREDITS_{d}.zip",
    "https://kgc0418-tdw-data-0.s3.amazonaws.com/sec/eod/SEC_CUMULATIVE_CREDITS_{d}.zip",
]
SN_DIR = ROOT / "data" / "sn_trades"

RATES_URLS = [
    "https://pddata.dtcc.com/ppd/api/report/cumulative/cftc/CFTC_CUMULATIVE_RATES_{d}.zip",
    "https://kgc0418-tdw-data-0.s3.amazonaws.com/cftc/eod/CFTC_CUMULATIVE_RATES_{d}.zip",
]


def fetch(d: date, urls: list[str] | None = None) -> bytes | None:
    import urllib.request
    tag = d.strftime("%Y_%m_%d")
    for u in urls or URLS:
        try:
            req = urllib.request.Request(u.format(d=tag), headers={"User-Agent": "Mozilla/5.0 (research; github.com/SachinMS206)"})
            with urllib.request.urlopen(req, timeout=60) as r:
                b = r.read()
            if b[:2] == b"PK":
                return b
        except Exception as e:  # noqa: BLE001
            print(f"  {u.format(d=tag)}: {e}")
    return None


def sample(kind: str, d: date, n: int = 400) -> None:
    """Save a small filtered sample of another DTCC report (RATES, or the SEC credit
    report) under tests/fixtures/, to develop and test parsers against real rows."""
    import urllib.request
    tag = d.strftime("%Y_%m_%d")
    urls = {"RATES": ["https://pddata.dtcc.com/ppd/api/report/cumulative/cftc/CFTC_CUMULATIVE_RATES_{d}.zip",
                      "https://kgc0418-tdw-data-0.s3.amazonaws.com/cftc/eod/CFTC_CUMULATIVE_RATES_{d}.zip"],
            "SEC_CREDITS": ["https://pddata.dtcc.com/ppd/api/report/cumulative/sec/SEC_CUMULATIVE_CREDITS_{d}.zip",
                            "https://kgc0418-tdw-data-0.s3.amazonaws.com/sec/eod/SEC_CUMULATIVE_CREDITS_{d}.zip"]}[kind]
    for u in urls:
        try:
            req = urllib.request.Request(u.format(d=tag), headers={"User-Agent": "Mozilla/5.0 (research)"})
            with urllib.request.urlopen(req, timeout=120) as r:
                b = r.read()
            if b[:2] != b"PK":
                continue
            df = read_report(b)
            print(kind, u.format(d=tag), df.shape)
            if kind == "RATES":
                txt = df.astype(str).apply(lambda c: c.str.contains("SOFR", case=False)).any(axis=1)
                df = df[txt & (df.get("Notional currency-Leg 1", pd.Series("USD", index=df.index)) == "USD")]
            out = ROOT / "tests" / "fixtures" / f"dtcc_{kind.lower()}_sample_{tag}.csv"
            df.head(n).to_csv(out, index=False)
            cols = {c: df[c].astype(str).value_counts().head(8).to_dict() for c in df.columns
                    if any(k in c for k in ("UPI", "Underl", "Product", "Expiration", "Effective", "notation"))}
            (out.with_suffix(".profile.json")).write_text(json.dumps({"rows_total": int(len(df)), "columns": list(df.columns),
                                                                      "top_values": cols}, indent=1, default=str))
            return
        except Exception as e:  # noqa: BLE001
            print("  ", u.format(d=tag), e)
    print(kind, "not available")


# ------------------------------------------------ intraday (slice reports) ----

SLICE_LIST = "https://kgc0418-tdw-data-0.s3.amazonaws.com/dashboard/Slice.json"
INTRADAY_OUT = ROOT / "data" / "cdx_intraday.json"
SLICE_CACHE = ROOT / "data" / "slice_cache"


def slice_files(d: date, listing: dict, key: str = "CFTC_CR") -> list[dict]:
    """Slice reports for one day from DTCC's dashboard listing (``Slice.json``).

    DTCC publishes each asset class as a run of small zip files every ~20 seconds
    (``CFTC_SLICE_CREDITS_YYYY_MM_DD_n.zip``); the listing covers the last two days.
    """
    tag = d.strftime("%Y_%m_%d")
    out = [e for e in listing.get(key, []) if f"_{tag}_" in e.get("fileName", "")]
    return sorted(out, key=lambda e: int(e["fileName"].rsplit("_", 1)[1].split(".")[0]))


def _get(url: str, timeout: int = 60) -> bytes:
    import urllib.request
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (research; github.com/SachinMS206)"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def fetch_slices(d: date, listing: dict | None = None, cache: pathlib.Path = SLICE_CACHE,
                 workers: int = 16) -> pd.DataFrame:
    """Download (or reuse cached) slice files for ``d`` and return the rows that
    matter for CDX: index trades plus every error/correction row (``clean`` needs
    those to drop busted trades)."""
    from concurrent.futures import ThreadPoolExecutor
    listing = listing if listing is not None else json.loads(_get(SLICE_LIST))
    files = slice_files(d, listing)
    day = cache / d.isoformat()
    day.mkdir(parents=True, exist_ok=True)
    for old in cache.iterdir():   # keep the cache small: the listing only spans two days anyway
        if old.is_dir() and old.name < (d - timedelta(days=3)).isoformat():
            shutil.rmtree(old, ignore_errors=True)

    def one(e: dict) -> pd.DataFrame | None:
        f = day / (e["fileName"].removesuffix(".zip") + ".csv")
        if f.exists():
            return pd.read_csv(f, low_memory=False) if f.stat().st_size else None
        try:
            df = read_report(_get(e["fullFilePath"]))
        except Exception as ex:  # noqa: BLE001  (a missing slice must not stop the rest)
            print("  slice", e["fileName"], ex)
            return None
        keep = df["UPI Underlier Name"].astype(str).isin(list(INDICES)) | df["Action type"].isin(["EROR", "CORR"])
        df = df[keep]
        if df.empty:
            f.write_text("")
            return None
        df.to_csv(f, index=False)
        return df

    with ThreadPoolExecutor(workers) as ex:
        parts = [x for x in ex.map(one, files) if x is not None]
    print(f"{d}: {len(files)} slices, {sum(len(x) for x in parts)} CDX/correction rows")
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def intraday_levels(raw: pd.DataFrame, d: date, prev: dict | None = None, bin_min: int = 15) -> dict:
    """Live CDX IG/HY 5y levels from the day's slices so far: last print, open,
    range, notional-weighted level per ``bin_min`` minutes, and change on the
    previous day's DTCC average (``prev``: index -> {"spread_bp", "price"})."""
    out: dict = {"date": d.isoformat(), "indices": {}}
    if raw.empty:
        return out
    c = clean(raw)
    if _YC[0] is None:
        try:
            _YC[0] = curve_for(d)
        except Exception:  # noqa: BLE001
            pass
    for name in INDICES:
        try:
            x = index_trades(c, name)
        except Exception as e:  # noqa: BLE001
            print("  intraday", name, e)
            continue
        if x.empty:
            continue
        col = "spread_bp" if name == "CDX.NA.IG" else "price"
        x = x.sort_values("ts")
        w = x["notional"].clip(upper=x["notional"].quantile(0.95))
        b = x.set_index("ts").assign(w=w.values, wl=(w * x[col]).values)[["w", "wl"]].resample(f"{bin_min}min").sum()
        b = b[b["w"] > 0]
        series = [[t.strftime("%Y-%m-%dT%H:%M:%SZ"), round(float(r.wl / r.w), 4), round(float(r.w) / 1e6, 1)]
                  for t, r in b.iterrows()]
        last = x.iloc[-1]
        rec = {"maturity": str(x["Expiration Date"].iloc[0]), "unit": "bp" if col == "spread_bp" else "price",
               "last": round(float(last[col]), 4), "last_ts": last["ts"].strftime("%Y-%m-%dT%H:%M:%SZ"),
               "open": round(float(x[col].iloc[0]), 4), "low": round(float(x[col].min()), 4),
               "high": round(float(x[col].max()), 4), "vwap": round(float((w * x[col]).sum() / w.sum()), 4),
               "trades": int(len(x)), "notional_mm": round(float(x["notional"].sum()) / 1e6, 1), "series": series}
        p = (prev or {}).get(name, {}).get(col)
        if p is not None and pd.notna(p):
            rec["prev"] = round(float(p), 4)
            rec["change"] = round(rec["last"] - float(p), 4)
        out["indices"][name] = rec
    return out


def prev_close(d: date) -> dict:
    if not OUT.exists():
        return {}
    cd = pd.read_csv(OUT)
    cd = cd[cd["date"] < d.isoformat()]
    if cd.empty:
        return {}
    last = cd[cd["date"] == cd["date"].max()]
    return {r["index"]: {"spread_bp": r["spread_bp"], "price": r.get("price"), "date": r["date"]} for _, r in last.iterrows()}


def intraday(d: date | None = None) -> dict:
    d = d or datetime.now(timezone.utc).date()
    listing = json.loads(_get(SLICE_LIST))
    res = intraday_levels(fetch_slices(d, listing), d, prev_close(d))
    if not res["indices"]:   # before today's first trade: show the latest session in the listing
        for back in range(1, 4):
            e = d - timedelta(days=back)
            if slice_files(e, listing):
                res = intraday_levels(fetch_slices(e, listing), e, prev_close(e))
                break
    res["asof"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    res["source"] = "DTCC SDR intraday slice reports (CFTC CREDITS)"
    INTRADAY_OUT.write_text(json.dumps(res, indent=1))
    return res


def main(argv: list[str]) -> None:
    cmd = argv[0] if argv else "fetch"
    if cmd == "intraday":
        r = intraday(date.fromisoformat(argv[1]) if len(argv) > 1 else None)
        print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "series"} for k, v in r["indices"].items()}, indent=1))
        return
    if cmd == "sample":
        sample(argv[1], date.fromisoformat(argv[2]))
        return
    if cmd == "parse":
        p = pathlib.Path(argv[1])
        stem = p.stem.split("CREDITS_")[-1][:10]
        d = datetime.strptime(stem, "%Y_%m_%d").date()
        print(json.dumps(process(read_report(p), d), indent=1))
        return
    if len(argv) > 1 and argv[1] == "backfill":
        n = int(argv[2]) if len(argv) > 2 else 120
        have = set(pd.read_csv(OUT)["date"]) if OUT.exists() else set()
        days, d = [], date.today() - timedelta(days=1)
        while len(days) < n:
            if d.weekday() < 5:
                days.append(d)
            d -= timedelta(days=1)
        days = [x for x in days if x.isoformat() not in have] if "--refresh" not in argv else days
    else:
        days = [date.fromisoformat(a) for a in argv[1:]]
    if not days:   # default: the last 5 business days not already stored
        have = set(pd.read_csv(OUT)["date"]) if OUT.exists() else set()
        d = date.today() - timedelta(days=1)
        while len(days) < 5:
            if d.weekday() < 5 and d.isoformat() not in have:
                days.append(d)
            d -= timedelta(days=1)
    only_sec = "--only-sec" in argv
    for d in sorted(days):
        sb = fetch(d, SEC_URLS)
        if sb is not None:
            sn = sn_records(read_report(sb), d)
            store_sn(sn, d)
            print(d, "single-name trades:", len(sn))
        if only_sec:
            continue
        rb = fetch(d, RATES_URLS)
        if rb is not None:
            sr = sofr_par_rates(read_report(rb), d)
            store_sofr(sr, d)
            print(d, "SOFR tenors:", len(sr))
        b = fetch(d)
        if b is None:
            print(f"{d}: no report")
            continue
        rows = process(read_report(b), d)
        print(d, [(r["index"], r["level"], r["trades"]) for r in rows])


if __name__ == "__main__":
    main(sys.argv[1:])
