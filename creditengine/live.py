"""Live market layer: real curves and traded CDX levels into the ISDA engine.

Inputs (``data/``, refreshed by GitHub Actions):
* ``fred.csv``: Treasury par yields and SOFR.
* ``sofr_curve.csv``: SOFR swap rates from trades reported to DTCC.
* ``cdx_daily.csv``: the notional-weighted level at which on-the-run 5y CDX IG and
  HY traded each day, from the DTCC public tape.
* ``cdx_intraday.json``: today's trades so far, when the live workflow has run.
* ``nowcast.json``: how CDX moves with credit and Treasury ETFs. Fitted on private
  price data; only the fitted numbers are stored.

Index contracts are priced at the last level CDX actually traded.
"""
from __future__ import annotations

import csv
import json
import math
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from . import dates as D
from .cds import CDS, flat_hazard_from_spread, quoted_spread_to_upfront, upfront_to_quoted_spread, value
from .curves import CurveInstruments, Deposit, DiscountCurve, HazardCurve, Swap, bootstrap_discount_curve
from .index import IndexOption, pedersen

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

UST_COLS = [("ust_1m", 1, "dep"), ("ust_3m", 3, "dep"), ("ust_6m", 6, "dep"), ("ust_1y", 12, "dep"),
            ("ust_2y", 2, "swap"), ("ust_3y", 3, "swap"), ("ust_5y", 5, "swap"), ("ust_7y", 7, "swap"),
            ("ust_10y", 10, "swap"), ("ust_20y", 20, "swap"), ("ust_30y", 30, "swap")]


def market_file(name: str) -> Path:
    """The full private file when it is here (data/private/, never committed), else the shared one."""
    private = DATA / "private" / name
    return private if private.exists() else DATA / name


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
    index: str
    close_bp: float
    close_date: str
    beta_credit: float      # bp of CDX spread per 1% credit-ETF return
    beta_rates: float       # bp of CDX spread per 1% Treasury-ETF return
    r2_oos: float           # out-of-sample R^2 of daily spread changes (last 25% of sample)
    move_bp: float | None = None
    live_bp: float | None = None
    asof: str | None = None


def fit_nowcast(index: str, cdx: dict[date, tuple[float, str]], etf: dict[date, tuple[float, float]]) -> Nowcast | None:
    """Regress daily CDX spread changes on same-day credit- and Treasury-ETF returns.

    ``cdx`` is {date: (spread bp, contract maturity)}; days on which the contract rolls are
    dropped. ``etf`` is {date: (credit ETF, Treasury ETF)}, adjusted closes. Quality is
    reported out of sample.
    """
    common = sorted(set(cdx) & set(etf))
    y, X = [], []
    for a, b in zip(common[:-1], common[1:]):
        if cdx[a][1] == cdx[b][1]:
            y.append(cdx[b][0] - cdx[a][0])
            X.append([1.0, math.log(etf[b][0] / etf[a][0]) * 100, math.log(etf[b][1] / etf[a][1]) * 100])
    if len(y) < 120:
        return None
    ya, Xa = np.array(y), np.array(X)
    n_tr = int(len(ya) * 0.75)
    b_tr = np.linalg.lstsq(Xa[:n_tr], ya[:n_tr], rcond=None)[0]
    r2 = 1 - (ya[n_tr:] - Xa[n_tr:] @ b_tr).var() / ya[n_tr:].var()
    b_all = np.linalg.lstsq(Xa, ya, rcond=None)[0]
    last = max(cdx)
    return Nowcast(index, cdx[last][0], last.isoformat(), float(b_all[1]), float(b_all[2]), float(r2))


def apply_nowcast(nc: Nowcast, quotes: dict, credit_etf: str, rates_etf: str) -> Nowcast:
    """Move the last traded level by today's ETF returns. Does nothing until the ETFs trade on a later day."""
    try:
        cq, rq = quotes[credit_etf], quotes[rates_etf]
        if cq["timestamp"][:10] <= nc.close_date:
            return nc
        rc = math.log(cq["last"] / cq["prevClose"]) * 100
        rr = math.log(rq["last"] / rq["prevClose"]) * 100
    except (KeyError, ValueError, TypeError, ZeroDivisionError):
        return nc
    nc.move_bp = nc.beta_credit * rc + nc.beta_rates * rr
    nc.live_bp, nc.asof = nc.close_bp + nc.move_bp, cq["timestamp"]
    return nc


NOWCAST_ETFS = {"CDX.NA.IG": ("LQD", "IEF"), "CDX.NA.HY": ("HYG", "IEI")}


def cdx_history(index: str) -> list[dict]:
    """Daily traded levels of one CDX index, oldest first."""
    with open(DATA / "cdx_daily.csv") as f:
        rows = [r for r in csv.DictReader(f) if r["index"] == index and r["spread_bp"]]
    return sorted(rows, key=lambda r: r["date"])


def refit_nowcasts() -> dict:
    """Fit both nowcasts on the private ETF history and store only the fitted numbers."""
    ed, er = load_csv(market_file("etf_daily.csv"))
    out = {}
    for index, (credit, rates) in NOWCAST_ETFS.items():
        etf = {d: (float(c), float(r)) for d, c, r in zip(ed, er[f"{credit}_adj"], er[f"{rates}_adj"])
               if not (np.isnan(c) or np.isnan(r))}
        nc = fit_nowcast(index, {date.fromisoformat(r["date"]): (float(r["spread_bp"]), r["maturity"]) for r in cdx_history(index)}, etf)
        if nc:
            out[index] = {k: round(v, 4) if isinstance(v, float) else v for k, v in asdict(nc).items() if v is not None}
    (DATA / "nowcast.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


def last_cdx(index: str, yc: DiscountCurve, coupon_bp: float, recovery: float) -> tuple[float, str]:
    """Latest traded spread in bp and when: today's last trade if there is one, else the last daily average."""
    day = cdx_history(index)[-1]
    p = DATA / "cdx_intraday.json"
    if p.exists():
        r = json.loads(p.read_text())
        v = r.get("indices", {}).get(index)
        if v and r["date"] >= day["date"]:
            level = float(v["last"])
            if v["unit"] != "bp":    # HY trades in price
                level = 1e4 * upfront_to_quoted_spread(date.fromisoformat(r["date"]), date.fromisoformat(v["maturity"]),
                                                       (100 - level) / 100, coupon_bp / 1e4, yc, recovery)
            return level, r["date"]
    return float(day["spread_bp"]), day["date"]


def price_index_contract(asof: date, yc: DiscountCurve, spread_bp: float, coupon_bp: float, recovery: float,
                         vol: float) -> dict:
    """5y index contract at a traded spread: upfront, risk and 3m options."""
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


def realised_vol(arr, window=63) -> float:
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
    quotes = {}
    qp = market_file("live_quotes.json")
    if qp.exists():
        quotes = json.loads(qp.read_text()).get("quotes", {})
    np_ = DATA / "nowcast.json"
    fitted = json.loads(np_.read_text()) if np_.exists() else {}

    out = {"generated": now.isoformat(timespec="seconds"), "curve_date": asof.isoformat(),
           "treasury_par_pct": yld,
           "zero_rates_pct": {str(t): yc_ust.zero_rate(D.add_months(asof, 12 * t)) * 100 for t in (1, 2, 3, 5, 7, 10, 20, 30)},
           "discount_curve": discount_curve,
           "sofr_pct": last_valid(fd, fr["sofr"])[1]}

    for label, index, cpn, rec in (("IG", "CDX.NA.IG", 100, 0.4), ("HY", "CDX.NA.HY", 500, 0.3)):
        hist = cdx_history(index)
        levels = np.array([float(r["spread_bp"]) for r in hist])
        spread_bp, when = last_cdx(index, yc, cpn, rec)
        nc = Nowcast(**fitted[index]) if index in fitted else None
        if nc and quotes:
            nc = apply_nowcast(nc, quotes, *NOWCAST_ETFS[index])
        vol = realised_vol(levels)
        out[label] = {
            "index": index, "close_bp": float(levels[-1]), "level_date": when,
            "nowcast": asdict(nc) if nc else None,
            "spread_used_bp": spread_bp,
            "realised_vol_3m": vol,
            "percentile_1y": float((levels[-252:] <= spread_bp).mean()),
            "contract": price_index_contract(asof, yc, spread_bp, cpn, rec, vol),
            "history": [(r["date"], float(r["spread_bp"])) for r in hist],
        }
    return out
