"""How exactly does the engine reproduce real CDX IG settlement cash?

    python research/cdx_cash_check.py -> research/results_cash_check.json

For every report day with a SOFR curve, every uncapped on-the-run CDX IG
trade with both a quoted spread and reported cash (data/cdx_trades): the
engine's settlement cash (upfront less accrued, ISDA standard model at the
trade's spread, discounted on that day's SOFR curve from reported swaps)
against the cash actually reported, in bp of notional. Run under the ISDA
model's weekends-only calendar and under New York business days, which is
what real trades settle on; the difference isolates the holiday effect.
"""
from __future__ import annotations

import json
import pathlib
import sys
from datetime import date

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from creditengine import cds as C  # noqa: E402
from creditengine import dates as D  # noqa: E402
from creditengine.live import sofr_curve  # noqa: E402

MAX_PER_DAY = 60


def daily_gaps(cal: str) -> pd.Series:
    files = sorted((ROOT / "data" / "cdx_trades").glob("*.csv.gz"))
    t = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    t = t[(t["index"] == "CDX.NA.IG") & t["cash_frac"].notna() & ~t["capped"] & t["spread_bp"].notna()]
    otr = t.groupby(["date", "maturity"])["notional"].sum().reset_index()
    otr = otr.loc[otr.groupby("date")["notional"].idxmax()].set_index("date")["maturity"]
    out = {}
    with D.calendar_context(cal):
        for d, g in t.groupby("date"):
            g = g[g["maturity"] == otr[d]].head(MAX_PER_DAY)
            td = date.fromisoformat(d)
            sc = sofr_curve(td, ROOT / "data" / "sofr_curve.csv", max_age_days=0)
            if sc is None or g.empty:
                continue
            yc = sc[0]
            mat = date.fromisoformat(otr[d])
            cds = C.CDS(td, mat, 0.01, 0.4)
            acc = 0.01 * cds.accrued_days() / 360
            gaps = [abs(abs(C.quoted_spread_to_upfront(td, mat, s / 1e4, 0.01, yc, 0.4) - acc) - c) * 1e4
                    for s, c in zip(g["spread_bp"], g["cash_frac"])]
            out[d] = float(np.median(gaps))
    return pd.Series(out)


def main() -> dict:
    w = daily_gaps("weekends")
    u = daily_gaps("usny")
    df = pd.DataFrame({"weekends": w, "usny": u}).dropna()
    hol = {d for y in (2025, 2026, 2027) for d in D.us_federal_holidays(y)}
    near = np.array([any(abs((date.fromisoformat(d) - h).days) <= 5 for h in hol) for d in df.index])
    res = {"days": int(len(df)),
           "median_gap_bp": {"weekends": round(float(df["weekends"].median()), 4), "usny": round(float(df["usny"].median()), 4)},
           "share_days_under_0_1bp": {"weekends": round(float((df["weekends"] < 0.1).mean()), 3),
                                      "usny": round(float((df["usny"] < 0.1).mean()), 3)},
           "days_within_5_days_of_a_holiday": int(near.sum()),
           "median_gap_near_holidays_bp": {"weekends": round(float(df.loc[near, "weekends"].median()), 4),
                                           "usny": round(float(df.loc[near, "usny"].median()), 4)},
           "worst_days_usny": {d: round(v, 4) for d, v in df["usny"].sort_values().tail(5).items()}}
    (ROOT / "research" / "results_cash_check.json").write_text(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    print(json.dumps(main(), indent=1))
