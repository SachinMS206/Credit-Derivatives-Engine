"""Shadow marks for Trade 1 on real CDX trades (DTCC public tape).

Trade 1's rules (entry, target, stop) are frozen on ICE OAS proxies and are NOT
changed by this script. What it adds is a second set of marks: the same
positions (sell $10m CDX HY protection, buy the registered IG notional) valued
at the notional-weighted average levels at which on-the-run CDX actually
traded each day (data/cdx_daily.csv), through the same ISDA engine. The gap
between the two P&Ls is the cost of the proxy.

    python research/trade1_cdx_shadow.py -> research/trade_1_cdx.json
"""
from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pipeline"))
from creditengine.cds import quoted_spread_to_upfront  # noqa: E402

OUT = ROOT / "research" / "trade_1_cdx.json"


def main() -> dict:
    cdx_path = ROOT / "data" / "cdx_daily.csv"
    t1 = json.loads((ROOT / "research" / "trade_1.json").read_text())
    p = t1["params"]
    beta = p["beta"]
    if not cdx_path.exists():
        return {}
    import dtcc  # noqa: E402  (curve helper)
    c = pd.read_csv(cdx_path)
    ig = c[c["index"] == "CDX.NA.IG"].set_index("date")
    hy = c[c["index"] == "CDX.NA.HY"].set_index("date")
    days = sorted(set(ig.index) & set(hy.index))
    levels = [{"date": d, "ig_bp": float(ig.at[d, "spread_bp"]), "hy_bp": float(hy.at[d, "spread_bp"]),
               "hy_price": float(hy.at[d, "price"]),
               "X_cdx_bp": round(float(hy.at[d, "spread_bp"]) - beta * float(ig.at[d, "spread_bp"]), 2),
               "ig_trades": int(ig.at[d, "trades"]), "hy_trades": int(hy.at[d, "trades"])} for d in days]
    out = {"note": "real on-the-run CDX levels (DTCC tape); Trade 1 rules still run on the registered OAS proxies",
           "status": t1["status"], "levels": levels}
    if t1["status"] in ("OPEN", "CLOSED") and t1.get("entry_date") in days:
        d0 = t1["entry_date"]
        n_hy, n_ig = t1["hy_notional"], t1["ig_notional"]
        mat = date.fromisoformat(t1["maturity"])

        def ups(d):
            yc = dtcc.curve_for(date.fromisoformat(d))
            u_ig = quoted_spread_to_upfront(date.fromisoformat(d), mat, ig.at[d, "spread_bp"] / 1e4,
                                            p["ig_coupon_bp"] / 1e4, yc)
            u_hy = (100 - hy.at[d, "price"]) / 100           # HY trades in price: upfront is direct
            return u_ig, u_hy

        u_ig0, u_hy0 = ups(d0)
        marks = []
        for d in [x for x in days if x >= d0 and (t1["status"] == "OPEN" or x <= t1["series"][-1]["date"])]:
            u_ig, u_hy = ups(d)
            nd = (date.fromisoformat(d) - date.fromisoformat(d0)).days
            pnl_hy = -n_hy * (u_hy - u_hy0) + n_hy * p["hy_coupon_bp"] / 1e4 * nd / 360
            pnl_ig = n_ig * (u_ig - u_ig0) - n_ig * p["ig_coupon_bp"] / 1e4 * nd / 360
            marks.append({"date": d, "pnl": int(round(pnl_hy + pnl_ig))})
        proxy = {s["date"]: s["pnl"] for s in t1["series"]}
        for m in marks:
            m["pnl_proxy"] = proxy.get(m["date"])
        out.update(entry_date=d0, marks=marks)
    OUT.write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    r = main()
    print(json.dumps({k: v for k, v in r.items() if k != "levels"}, indent=1), r.get("levels", [])[-1:])
