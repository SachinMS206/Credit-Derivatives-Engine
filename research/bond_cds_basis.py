"""Does the CDS market charge more for AI borrowers than their bonds do?

    python research/bond_cds_basis.py -> research/results_bond_cds_basis.json

For each month end, compares two 5-year credit spreads for the same company:
* CDS: median of real single-name trades maturing in 4-6 years over the last
  15 days (sign-resolved by single_name_curves.py);
* bonds: median spread over the SOFR curve of bonds maturing in 3.5-6.5 years.
  Prices are medians of US funds' own month-end valuations (SEC Form N-PORT,
  data/ai_bond_marks.csv), so they are valuations, not trades.

Basis = CDS spread - bond spread. Positive means protection costs more than the
bonds imply. No adjustment for funding, liquidity, accrued-on-default or the
cheapest-to-deliver option, and bond funds may mark a few days off month end.
"""
from __future__ import annotations

import json
import math
import sys
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "pipeline", ROOT / "research"):
    sys.path.insert(0, str(p))
import dtcc  # noqa: E402
import single_name_curves as sn  # noqa: E402

NAMES = {"ORACLE": "ORACLE", "COREWEAVE": "COREWEAVE", "BROADCOM": "BROADCOM",
         "AMAZON COM": "AMAZON", "ALPHABET": "ALPHABET"}
MIN_TRADES, MIN_FUNDS = 3, 5


def coupon_dates(maturity: date, asof: date) -> list[date]:
    out, y, m = [], maturity.year, maturity.month
    d = maturity
    while d > asof:
        out.append(d)
        y, m = (y, m - 6) if m > 6 else (y - 1, m + 6)
        d = date(y, m, min(maturity.day, 28))
    return out


def bond_spread(price: float, coupon: float, maturity: date, asof: date, yc) -> float:
    """Constant spread over `yc`, in bp, that reprices a semi-annual bond quoted clean per 100."""
    flows = coupon_dates(maturity, asof)
    accrued = coupon / 2 * (1 - min(1.0, (min(flows) - asof).days / 182.5))
    dirty = price / 100 + accrued

    def pv(s: float) -> float:
        return sum((coupon / 2 + (d == maturity)) * yc.df(d) * math.exp(-s * (d - asof).days / 365.25) for d in flows)

    lo, hi = -0.05, 0.60
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if pv(mid) > dirty else (lo, mid)
    return 1e4 * lo


def last_weekday(month: str) -> date:
    d = pd.Period(month).end_time.date()
    while d.weekday() > 4:
        d -= timedelta(1)
    return d


def main() -> dict:
    curve = lru_cache(None)(lambda d: dtcc.curve_for(d))
    t = sn.load()
    cds = sn.robust(sn.resolve(t[t.entity.isin(NAMES)], curve))
    cds["day"] = pd.to_datetime(cds.date).dt.date
    cds["years"] = (pd.to_datetime(cds.maturity) - pd.to_datetime(cds.date)).dt.days / 365.25
    bonds = pd.read_csv(ROOT / "data/ai_bond_marks.csv")
    bonds["mat"] = pd.to_datetime(bonds.maturity).dt.date
    rows = []
    for month in sorted(bonds.month.unique()):
        d = last_weekday(month)
        yc = curve(d)
        yc = yc[0] if isinstance(yc, tuple) else yc
        for entity, issuer in NAMES.items():
            q = cds[(cds.entity == entity) & (cds.day <= d) & (cds.day > d - timedelta(15)) & cds.years.between(4, 6)]
            b = bonds[(bonds.month == month) & (bonds.issuer == issuer) & (bonds.funds >= MIN_FUNDS) & (bonds.coupon > 2)]
            b = b[(pd.to_datetime(b.mat) - pd.Timestamp(d)).dt.days.div(365.25).between(3.5, 6.5)]
            if len(q) < MIN_TRADES or b.empty:
                continue
            s = pd.Series([bond_spread(x.price, x.coupon / 100, x.mat, d, yc) for x in b.itertuples()]).median()
            c = q.spread.median()
            rows.append({"month": month, "issuer": issuer, "cds_bp": round(c), "cds_trades": len(q),
                         "bond_bp": round(s), "bonds": len(b), "basis_bp": round(c - s)})
    r = pd.DataFrame(rows)
    out = {"rows": rows, "positive_months": {i: f"{int((g.basis_bp > 0).sum())} of {len(g)}" for i, g in r.groupby("issuer")}}
    (ROOT / "research/results_bond_cds_basis.json").write_text(json.dumps(out, indent=1) + "\n")
    print(r.to_string(index=False), "\n", out["positive_months"])
    return out


if __name__ == "__main__":
    main()
