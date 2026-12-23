"""Track pre-registered Trade 1 (research/TRADE_1.md): beta-neutral CDX HY vs IG compression.

    python research/trade_tracker.py          -> research/trade_1.json, charts/09_trade1.png

Runs every weekday in the data workflow after FRED is refreshed. Both legs are
repriced through the ISDA engine each day (quoted spread -> upfront at the
standard coupon, Treasury curve bootstrapped that day) and coupons accrue
Act/360. Quoted spreads are proxied by ICE BofA OAS (see TRADE_1.md). Those may not be
republished, so the rules run on the private file and only status and P&L are written out.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from creditengine import dates as D  # noqa: E402
from creditengine.cds import quoted_spread_to_upfront  # noqa: E402
from creditengine.live import UST_COLS, load_csv, market_file, treasury_curve  # noqa: E402

PARAMS_PATH = ROOT / "research" / "trade_1_params.json"
OUT = ROOT / "research" / "trade_1.json"
CHART = ROOT / "charts" / "09_trade1.png"


def canonical_hash(params: dict) -> str:
    return hashlib.sha256(json.dumps(params, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def load_params() -> dict:
    doc = json.loads(PARAMS_PATH.read_text())
    if canonical_hash(doc["params"]) != doc["sha256"]:
        raise SystemExit("Trade 1 parameters do not match their registered hash; refusing to run.")
    return doc["params"]


def residual(hy_bp: float, ig_bp: float, beta: float) -> float:
    return hy_bp - beta * ig_bp


def upfronts(day: date, maturity: date, ig: float, hy: float, yields: dict, p: dict):
    yc = treasury_curve(day, yields)
    u_ig = quoted_spread_to_upfront(day, maturity, ig, p["ig_coupon_bp"] / 1e4, yc)
    u_hy = quoted_spread_to_upfront(day, maturity, hy, p["hy_coupon_bp"] / 1e4, yc)
    return yc, u_ig, u_hy


def cs01(day: date, maturity: date, spread: float, coupon: float, yc) -> float:
    """Change in buyer upfront per unit notional for a +1bp move in the quoted spread."""
    return (quoted_spread_to_upfront(day, maturity, spread + 1e-4, coupon, yc)
            - quoted_spread_to_upfront(day, maturity, spread, coupon, yc))


def run() -> dict:
    p = load_params()
    dates_, cols = load_csv(market_file("fred.csv"))
    reg = date.fromisoformat(p["registered"])
    obs, held = [], {}
    for i, d in enumerate(dates_):
        for c, _, _ in UST_COLS:  # carry the last Treasury print over bond-market holidays
            if not math.isnan(cols[c][i]):
                held[c] = float(cols[c][i])
        if not (math.isnan(cols["ig_oas"][i]) or math.isnan(cols["hy_oas"][i])):
            obs.append((d, float(cols["ig_oas"][i]) / 100, float(cols["hy_oas"][i]) / 100, dict(held)))
    beta = p["beta"]
    latest = obs[-1]
    out = {"trade": "Trade 1: beta-neutral CDX HY vs IG compression", "params_sha256": json.loads(PARAMS_PATH.read_text())["sha256"],
           "params": p, "latest_date": latest[0].isoformat(),
           "latest_X_bp": round(residual(latest[2] * 1e4, latest[1] * 1e4, beta), 2)}

    after = [o for o in obs if o[0] >= reg]
    if not after:
        out["status"] = "AWAITING_ENTRY"
        return out
    d0, ig0, hy0, y0 = after[0]
    x0 = residual(hy0 * 1e4, ig0 * 1e4, beta)
    if x0 < p["void_below_X_bp"]:
        out.update(status="VOID", entry_date=d0.isoformat(), entry_X_bp=round(x0, 2))
        return out

    maturity = D.standard_maturity(d0, 5)
    yc0, u_ig0, u_hy0 = upfronts(d0, maturity, ig0, hy0, y0, p)
    cs_ig = cs01(d0, maturity, ig0, p["ig_coupon_bp"] / 1e4, yc0)
    cs_hy = cs01(d0, maturity, hy0, p["hy_coupon_bp"] / 1e4, yc0)
    n_hy = p["hy_notional"]
    n_ig = beta * cs_hy * n_hy / cs_ig
    stop = x0 + p["stop_offset_bp"]

    series, status, exit_reason = [], "OPEN", None
    for k, (d, ig, hy, y) in enumerate(after):
        _, u_ig, u_hy = upfronts(d, maturity, ig, hy, y, p)
        days = (d - d0).days
        pnl_hy = -n_hy * (u_hy - u_hy0) + n_hy * p["hy_coupon_bp"] / 1e4 * days / 360
        pnl_ig = n_ig * (u_ig - u_ig0) - n_ig * p["ig_coupon_bp"] / 1e4 * days / 360
        x = residual(hy * 1e4, ig * 1e4, beta)
        series.append({"date": d.isoformat(), "ig_bp": round(ig * 1e4, 1), "hy_bp": round(hy * 1e4, 1),
                       "X_bp": round(x, 2), "pnl_hy": int(round(pnl_hy)), "pnl_ig": int(round(pnl_ig)),
                       "pnl": int(round(pnl_hy + pnl_ig))})
        if k == 0:
            continue
        if x <= p["target_X_bp"]:
            status, exit_reason = "CLOSED", "target"
        elif x >= stop:
            status, exit_reason = "CLOSED", "stop"
        elif k >= p["time_stop_trading_days"]:
            status, exit_reason = "CLOSED", "time"
        if status == "CLOSED":
            break

    last = series[-1]
    out.update(status=status, exit_reason=exit_reason, entry_date=d0.isoformat(), maturity=maturity.isoformat(),
               entry_X_bp=round(x0, 2), target_X_bp=p["target_X_bp"], stop_X_bp=round(stop, 2),
               entry_ig_bp=round(ig0 * 1e4, 1), entry_hy_bp=round(hy0 * 1e4, 1),
               hy_notional=n_hy, ig_notional=round(n_ig), hy_cs01_usd=round(cs_hy * n_hy), ig_cs01_usd=round(cs_ig * n_ig),
               net_carry_usd_per_year=round(n_hy * p["hy_coupon_bp"] / 1e4 - n_ig * p["ig_coupon_bp"] / 1e4),
               pnl_usd=last["pnl"], last_mark=last["date"], days_held=len(series) - 1, series=series)
    return out


KEEP = ("trade", "params_sha256", "params", "status", "exit_reason", "entry_date", "maturity", "hy_notional", "ig_notional",
        "net_carry_usd_per_year", "pnl_usd", "last_mark", "days_held")


def public(res: dict, keep: tuple[str, ...] = KEEP) -> dict:
    """What may be published: rules, status and P&L. No index level, or number that gives one away."""
    out = {k: res[k] for k in keep if k in res}
    if "series" in res:
        out["series"] = [{"date": s["date"], "pnl": s["pnl"]} for s in res["series"]]
    return out


def chart(res: dict) -> None:
    if "series" not in res:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    import pandas as pd
    s = pd.DataFrame(res["series"])
    s["date"] = pd.to_datetime(s["date"])
    fig, ax = plt.subplots(figsize=(9.5, 3.1))
    ax.plot(s["date"], s["pnl"] / 1e3, color="#f47230", marker="o", ms=3)
    ax.axhline(0, color="#666666", lw=0.8)
    ax.set_title("Trade 1: paper P&L ($000, incl. carry)")
    loc = mdates.AutoDateLocator(maxticks=6)
    ax.xaxis.set_major_locator(loc)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
    fig.tight_layout()
    CHART.parent.mkdir(exist_ok=True)
    fig.savefig(CHART, bbox_inches="tight", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    res = public(run())
    OUT.write_text(json.dumps(res, indent=2))
    chart(res)
    print(res["status"], res.get("entry_date"), "P&L", res.get("pnl_usd"))
