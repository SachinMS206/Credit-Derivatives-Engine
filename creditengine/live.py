"""Live market layer: real curves and spreads into the ISDA engine.

Inputs (``data/``, refreshed by GitHub Actions):
* ``fred.csv``: Treasury par yields, SOFR, ICE BofA IG/HY option-adjusted
  spreads, VIX.
* ``etf_daily.csv`` and ``live_quotes.json``: credit and Treasury ETF prices
  (Tiingo), used to nowcast today's spread move intraday.

What is and is not a CDS quote. ICE OAS is a *cash bond* spread. There is
no free CDX feed, so the live "index contract" here is a hypothetical 5y
CDS whose quoted spread equals the ICE index OAS. It shows the engine
pricing off live inputs (upfront at standard coupons, CS01, jump-to-default,
options); it is not a dealer CDX quote.
"""
from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from . import dates as D
from .cds import CDS, flat_hazard_from_spread, quoted_spread_to_upfront, value
from .curves import CurveInstruments, Deposit, DiscountCurve, HazardCurve, Swap, bootstrap_discount_curve
from .index import IndexOption, pedersen

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

UST_COLS = [("ust_1m", 1, "dep"), ("ust_3m", 3, "dep"), ("ust_6m", 6, "dep"), ("ust_1y", 12, "dep"),
            ("ust_2y", 2, "swap"), ("ust_3y", 3, "swap"), ("ust_5y", 5, "swap"), ("ust_7y", 7, "swap"),
            ("ust_10y", 10, "swap"), ("ust_20y", 20, "swap"), ("ust_30y", 30, "swap")]


def load_csv(path: Path) -> tuple[list[date], dict[str, np.ndarray]]:
    with open(path) as f:
        rows = list(csv.reader(f))
    head, body = rows[0], rows[1:]
    dates_ = [date.fromisoformat(r[0]) for r in body]
    cols = {h: np.array([float(r[i]) if r[i] not in ("", ".") else np.nan for r in body])
            for i, h in enumerate(head) if i}
    return dates_, cols


def last_valid(dates_, arr):
    idx = np.where(~np.isnan(arr))[0]
    if not len(idx):
        return None, None
    return dates_[idx[-1]], float(arr[idx[-1]])


def treasury_curve(asof: date, yields_pct: dict[str, float]) -> DiscountCurve:
    """Bootstrap a discount curve from Treasury par yields.

    Bills (1m-1y) are treated as money-market rates, and coupon tenors as
    semi-annual par bonds. Treasuries rather than SOFR swaps, because there
    is no free swap-rate feed; the difference (swap spreads) is a few bp.
    """
    deps: list[Deposit] = []
    swaps: list[Swap] = []
    for col, n, kind in UST_COLS:
        y = yields_pct.get(col)
        if y is None or math.isnan(y):
            continue
        if kind == "dep":
            deps.append(Deposit(n, y / 100))
        else:
            swaps.append(Swap(n, y / 100))
    return bootstrap_discount_curve(CurveInstruments(asof, deps, swaps))


def sofr_curve(asof: date, path: Path | None = None, max_age_days: int = 5) -> tuple[DiscountCurve, str] | None:
    """SOFR OIS discount curve bootstrapped from par rates stored by the DTCC
    pipeline (data/sofr_curve.csv: spot-starting SOFR swaps reported that day).

    Returns (curve, rates_date), or None if no rates within ``max_age_days``.
    Short tenors are single-payment (ACT/360 simple); 1y+ swaps pay annual ACT/360.
    """
    path = path or DATA / "sofr_curve.csv"
    if not path.exists():
        return None
    with path.open() as fh:
        rows = [r for r in csv.DictReader(fh) if date.fromisoformat(r["date"]) <= asof]
    if not rows:
        return None
    last = max(r["date"] for r in rows)
    if (asof - date.fromisoformat(last)).days > max_age_days:
        return None
    r = [(int(x["tenor_m"]), float(x["rate"])) for x in rows if x["date"] == last]
    deps = [Deposit(m, v) for m, v in r if m < 12]
    swaps = [Swap(m // 12, v, 12, "act360") for m, v in r if m >= 12 and m % 12 == 0]
    if len(swaps) < 3:
        return None
    return bootstrap_discount_curve(CurveInstruments(asof, deps, swaps)), last


@dataclass
class Nowcast:
    name: str
    close_oas_bp: float
    close_date: str
    beta_credit: float      # bp of OAS per 1% credit-ETF return
    beta_rates: float       # bp of OAS per 1% Treasury-ETF return
    r2_oos: float           # out-of-sample R^2 of daily OAS changes (last 25% of sample)
    live_oas_bp: float | None = None
    move_bp: float | None = None
    asof: str | None = None


def fit_nowcast(fred_dates, fred, etf_dates, etf, oas_col, credit_etf, rates_etf) -> Nowcast | None:
    """Regress daily OAS changes on same-day credit- and Treasury-ETF returns.

    OAS is marked at the close, the ETFs trade all day, so the fitted
    relation turns an intraday ETF move into a spread estimate before the
    next official print. Fitted on the overlap (FRED keeps ~3 years of ICE
    data); quality is reported out of sample.
    """
    if etf is None:
        return None
    fd = {d: v for d, v in zip(fred_dates, fred[oas_col]) if not np.isnan(v)}
    ed = {d: (c, r) for d, c, r in zip(etf_dates, etf[f"{credit_etf}_adj"], etf[f"{rates_etf}_adj"])
          if not (np.isnan(c) or np.isnan(r))}
    common = sorted(set(fd) & set(ed))
    if len(common) < 120:
        return None
    oas = np.array([fd[d] for d in common]) * 100
    c = np.array([ed[d][0] for d in common])
    r = np.array([ed[d][1] for d in common])
    y = np.diff(oas)
    X = np.column_stack([np.ones(len(y)), np.diff(np.log(c)) * 100, np.diff(np.log(r)) * 100])
    n_tr = int(len(y) * 0.75)
    b_tr = np.linalg.lstsq(X[:n_tr], y[:n_tr], rcond=None)[0]
    resid = y[n_tr:] - X[n_tr:] @ b_tr
    r2 = 1 - resid.var() / y[n_tr:].var()
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    d_last, v_last = last_valid(fred_dates, fred[oas_col])
    return Nowcast(oas_col, v_last * 100, d_last.isoformat(), float(b[1]), float(b[2]), float(r2))


def apply_nowcast(nc: Nowcast, etf_dates, etf, quotes: dict, credit_etf, rates_etf) -> Nowcast:
    """Move the last official OAS by the ETF returns since that date's close."""
    try:
        base_idx = max(i for i, d in enumerate(etf_dates) if d.isoformat() <= nc.close_date)
        cq, rq = quotes[credit_etf], quotes[rates_etf]
        # use close (unadjusted) prices for the intraday return against the last OAS date
        c0, r0 = etf[f"{credit_etf}_close"][base_idx], etf[f"{rates_etf}_close"][base_idx]
        rc = (math.log(cq["last"] / c0)) * 100
        rr = (math.log(rq["last"] / r0)) * 100
    except (KeyError, ValueError, TypeError, ZeroDivisionError):
        return nc
    move = nc.beta_credit * rc + nc.beta_rates * rr
    nc.move_bp, nc.live_oas_bp, nc.asof = move, nc.close_oas_bp + move, cq.get("timestamp")
    return nc


def price_index_contract(asof: date, yc: DiscountCurve, spread_bp: float, coupon_bp: float, recovery: float,
                         vol: float) -> dict:
    """Hypothetical 5y contract quoted at the index spread: upfront, risk and 3m options."""
    m5 = D.standard_maturity(asof, 5)
    s = spread_bp / 1e4
    c = coupon_bp / 1e4
    h = flat_hazard_from_spread(asof, m5, s, yc, recovery)
    hc = HazardCurve.flat(asof, h)
    v = value(CDS(asof, m5, c, recovery), yc, hc)
    up = v.upfront(c)
    up_bumped = quoted_spread_to_upfront(asof, m5, s + 1e-4, c, yc, recovery)
    N = 10_000_000
    expiry = _third_wednesday_after(asof, 3)
    out = {"maturity": m5.isoformat(), "spread_bp": spread_bp, "coupon_bp": coupon_bp, "recovery": recovery,
           "upfront_pct": up * 100, "price": 100 - up * 100, "risky_duration": v.risky_duration(),
           "cs01_per_10mm": (up_bumped - up) * N, "jtd_per_10mm": ((1 - recovery) - up) * N,
           "default_prob_5y": 1 - hc.survival(m5), "hazard": h}
    opt = []
    for k_mult in (0.9, 1.0, 1.1):
        K = s * k_mult
        ov = pedersen(IndexOption(asof, expiry, m5, K, c, recovery), yc, s, vol)
        opt.append({"strike_bp": K * 1e4, "payer_bp": ov.payer * 1e4, "receiver_bp": ov.receiver * 1e4})
    out["options"] = {"expiry": expiry.isoformat(), "vol": vol, "rows": opt}
    return out


def _third_wednesday_after(d: date, months: int) -> date:
    m = D.add_months(date(d.year, d.month, 1), months)
    first = date(m.year, m.month, 1)
    wed = first + timedelta(days=(2 - first.weekday()) % 7)
    return wed + timedelta(days=14)


def realised_vol(dates_, arr, window=63) -> float:
    x = arr[~np.isnan(arr)]
    if len(x) < window + 1:
        return 0.4
    r = np.diff(np.log(x[-(window + 1):]))
    return float(r.std() * np.sqrt(252))


def build_live(now: datetime | None = None) -> dict:
    now = now or datetime.now(timezone.utc)
    fd, fr = load_csv(DATA / "fred.csv")
    yld = {}
    curve_date = None
    for col, _, _ in UST_COLS:
        d, v = last_valid(fd, fr[col])
        if v is not None:
            yld[col] = v
            curve_date = max(curve_date, d) if curve_date else d
    if curve_date is None:
        raise RuntimeError("no Treasury yields in the data")
    asof: date = curve_date
    yc_ust = treasury_curve(asof, yld)
    so = sofr_curve(asof)
    yc, discount_curve = (so[0], f"SOFR OIS from DTCC-reported swaps ({so[1]})") if so else (yc_ust, "US Treasuries")
    etf_path = DATA / "etf_daily.csv"
    ed, er = load_csv(etf_path) if etf_path.exists() else (None, None)
    quotes = {}
    qp = DATA / "live_quotes.json"
    if qp.exists():
        quotes = json.loads(qp.read_text()).get("quotes", {})

    out = {"generated": now.isoformat(timespec="seconds"), "curve_date": asof.isoformat(),
           "treasury_par_pct": yld,
           "zero_rates_pct": {str(t): yc_ust.zero_rate(D.add_months(asof, 12 * t)) * 100 for t in (1, 2, 3, 5, 7, 10, 20, 30)},
           "discount_curve": discount_curve,
           "sofr_pct": last_valid(fd, fr["sofr"])[1], "vix": last_valid(fd, fr["vix"])[1]}

    specs = [("IG", "ig_oas", "LQD", "IEF", 100, 0.4), ("HY", "hy_oas", "HYG", "IEI", 500, 0.3)]
    for label, col, cetf, retf, cpn, rec in specs:
        d, v = last_valid(fd, fr[col])
        spread_bp = v * 100
        nc = fit_nowcast(fd, fr, ed, er, col, cetf, retf) if er is not None else None
        if nc and quotes:
            nc = apply_nowcast(nc, ed, er, quotes, cetf, retf)
        live_bp = nc.live_oas_bp if nc and nc.live_oas_bp is not None else spread_bp
        vol = realised_vol(fd, fr[col])
        hist = [(dd.isoformat(), x * 100) for dd, x in zip(fd, fr[col]) if not np.isnan(x)]
        out[label] = {
            "oas_close_bp": spread_bp, "oas_date": d.isoformat(),
            "nowcast": nc.__dict__ if nc else None,
            "spread_used_bp": live_bp,
            "realised_vol_3m": vol,
            "percentile_3y": float((np.array([h for _, h in hist]) <= spread_bp).mean()),
            "contract": price_index_contract(asof, yc, live_bp, cpn, rec, vol),
            "history": hist[-780:],
        }
    ratings = {}
    for col in ("bbb_oas", "bb_oas", "b_oas", "ccc_oas"):
        d, v = last_valid(fd, fr[col])
        ratings[col.replace("_oas", "").upper()] = v * 100 if v is not None else None
    out["ratings_oas_bp"] = ratings
    base = last_valid(fd, fr["moodys_baa"])[1] - last_valid(fd, fr["ust_10y"])[1]
    out["baa_minus_10y_bp"] = base * 100
    return out
