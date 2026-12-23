"""Track pre-registered Trades 2 and 3 (research/TRADE_2.md, research/TRADE_3.md).

    python research/trades_2_3.py   -> research/trade_2.json, research/trade_3.json,
                                       charts/16_trade2.png, charts/17_trade3.png

Runs every weekday in the data workflow after FRED is refreshed. Each trade's
parameters are checked against the SHA-256 recorded when it was registered; the
script refuses to run if they have been edited.

Trade 2: DV01-neutral 2s10s Treasury steepener (long 2y, short 10y), each leg a
fixed-coupon bond priced off that day's par yield, financed at SOFR.
Trade 3: single-B vs BB decompression on ICE BofA OAS proxies with a fixed
spread duration, beta-weighted 1.33x. ICE data may not be republished, so only status and P&L are
written out for this one.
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

from creditengine.live import load_csv, market_file  # noqa: E402

RESEARCH = ROOT / "research"
CHARTS = ROOT / "charts"


def canonical_hash(params: dict) -> str:
    return hashlib.sha256(json.dumps(params, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def load_params(n: int) -> tuple[dict, str]:
    doc = json.loads((RESEARCH / f"trade_{n}_params.json").read_text())
    if canonical_hash(doc["params"]) != doc["sha256"]:
        raise SystemExit(f"Trade {n} parameters do not match their registered hash; refusing to run.")
    return doc["params"], doc["sha256"]


def observations(cols_needed: list[str]) -> list[tuple[date, dict]]:
    dates_, cols = load_csv(market_file("fred.csv"))
    out = []
    for i, d in enumerate(dates_):
        vals = {c: cols[c][i] for c in cols_needed}
        if not any(math.isnan(v) for v in vals.values()):
            out.append((d, {c: float(v) for c, v in vals.items()}))
    return out


# ---------------------------------------------------------------- bond maths
def bond_price(coupon: float, y: float, years: float) -> float:
    """Clean price per 100 of a semi-annual fixed-coupon bond with `years` to maturity, flat yield y.

    Dirty price minus accrued interest, so the price is continuous across coupon dates
    (coupon income is counted separately as carry)."""
    if years <= 0:
        return 100.0
    n = years * 2
    k = n - math.floor(n)  # periods to the next coupon
    if k < 1e-9:
        k = 1.0
    times = [k + j for j in range(int(round(n - k)) + 1)]
    df = lambda t: (1 + y / 2) ** (-t)  # noqa: E731
    dirty = sum(100 * coupon / 2 * df(t) for t in times) + 100 * df(times[-1])
    return dirty - 100 * coupon / 2 * (1 - k)


def dv01(coupon: float, y: float, years: float) -> float:
    """Price change per 100 notional for a 1bp fall in yield."""
    return bond_price(coupon, y - 1e-4, years) - bond_price(coupon, y, years)


def years_between(a: date, b: date) -> float:
    return (b - a).days / 365.25


def status_after(k: int, x: float, target: float, stop: float, p: dict, higher_is_better: bool) -> tuple[str, str | None]:
    if k == 0:
        return "OPEN", None
    if (x >= target) if higher_is_better else (x <= target):
        return "CLOSED", "target"
    if (x <= stop) if higher_is_better else (x >= stop):
        return "CLOSED", "stop"
    if k >= p["time_stop_trading_days"]:
        return "CLOSED", "time"
    return "OPEN", None


# ---------------------------------------------------------------- Trade 2
def run_trade_2() -> dict:
    p, sha = load_params(2)
    obs = observations(["ust_2y", "ust_10y", "sofr"])
    latest_d, latest = obs[-1]
    out = {"trade": "Trade 2: DV01-neutral 2s10s Treasury steepener", "params_sha256": sha, "params": p,
           "latest_date": latest_d.isoformat(), "latest_spread_bp": round((latest["ust_10y"] - latest["ust_2y"]) * 100, 2)}
    start = date.fromisoformat(p["entry_on_or_after"])
    after = [o for o in obs if o[0] >= start]
    if not after:
        out["status"] = "AWAITING_ENTRY"
        return out
    d0, v0 = after[0]
    s0 = (v0["ust_10y"] - v0["ust_2y"]) * 100
    if s0 > p["void_above_bp"]:
        out.update(status="VOID", entry_date=d0.isoformat(), entry_spread_bp=round(s0, 2))
        return out
    c2, c10 = v0["ust_2y"] / 100, v0["ust_10y"] / 100
    m2, m10 = date(d0.year + 2, d0.month, min(d0.day, 28)), date(d0.year + 10, d0.month, min(d0.day, 28))
    p2_0, p10_0 = bond_price(c2, c2, years_between(d0, m2)), bond_price(c10, c10, years_between(d0, m10))
    dv2, dv10 = dv01(c2, c2, years_between(d0, m2)), dv01(c10, c10, years_between(d0, m10))
    n10 = p["short_10y_notional"]
    n2 = n10 * dv10 / dv2
    target, stop = s0 + p["target_offset_bp"], s0 - p["stop_offset_bp"]
    series, status, reason = [], "OPEN", None
    for k, (d, v) in enumerate(after):
        y2, y10, sofr = v["ust_2y"] / 100, v["ust_10y"] / 100, v["sofr"] / 100
        days = (d - d0).days
        p2, p10 = bond_price(c2, y2, years_between(d, m2)), bond_price(c10, y10, years_between(d, m10))
        pnl2 = n2 * (p2 - p2_0) / 100 + n2 * (c2 - sofr) * days / 360 * (p2_0 / 100)
        pnl10 = -n10 * (p10 - p10_0) / 100 - n10 * (c10 - sofr) * days / 360 * (p10_0 / 100)
        s = (v["ust_10y"] - v["ust_2y"]) * 100
        series.append({"date": d.isoformat(), "y2": v["ust_2y"], "y10": v["ust_10y"], "spread_bp": round(s, 2),
                       "pnl_2y": int(round(pnl2)), "pnl_10y": int(round(pnl10)), "pnl": int(round(pnl2 + pnl10))})
        status, reason = status_after(k, s, target, stop, p, higher_is_better=True)
        if status == "CLOSED":
            break
    last = series[-1]
    out.update(status=status, exit_reason=reason, entry_date=d0.isoformat(), entry_spread_bp=round(s0, 2),
               target_bp=round(target, 2), stop_bp=round(stop, 2), long_2y_notional=round(n2), short_10y_notional=n10,
               dv01_usd_per_bp=round(dv10 * n10 / 100), pnl_usd=last["pnl"], last_mark=last["date"],
               days_held=len(series) - 1, series=series)
    return out


# ---------------------------------------------------------------- Trade 3
def run_trade_3() -> dict:
    p, sha = load_params(3)
    obs = observations(["b_oas", "bb_oas"])
    beta = p["beta"]
    resid = lambda v: v["b_oas"] * 100 - beta * v["bb_oas"] * 100  # noqa: E731
    latest_d, latest = obs[-1]
    out = {"trade": "Trade 3: single-B vs BB high-yield decompression", "params_sha256": sha, "params": p,
           "latest_date": latest_d.isoformat(), "latest_Y_bp": round(resid(latest), 2)}
    start = date.fromisoformat(p["entry_on_or_after"])
    after = [o for o in obs if o[0] >= start]
    if not after:
        out["status"] = "AWAITING_ENTRY"
        return out
    d0, v0 = after[0]
    y0 = resid(v0)
    if y0 < p["void_below_Y_bp"]:
        out.update(status="VOID", entry_date=d0.isoformat(), entry_Y_bp=round(y0, 2))
        return out
    nb, sd = p["b_notional"], p["spread_duration_years"]
    nbb = beta * nb
    b0, bb0 = v0["b_oas"] * 100, v0["bb_oas"] * 100
    carry_per_year = nbb * bb0 / 1e4 - nb * b0 / 1e4
    target, stop = y0 + p["target_offset_bp"], y0 - p["stop_offset_bp"]
    series, status, reason = [], "OPEN", None
    for k, (d, v) in enumerate(after):
        b, bb = v["b_oas"] * 100, v["bb_oas"] * 100
        days = (d - d0).days
        pnl_b = nb * sd * (b - b0) / 1e4 - nb * b0 / 1e4 * days / 360
        pnl_bb = -nbb * sd * (bb - bb0) / 1e4 + nbb * bb0 / 1e4 * days / 360
        y = resid(v)
        series.append({"date": d.isoformat(), "b_bp": round(b, 1), "bb_bp": round(bb, 1), "Y_bp": round(y, 2),
                       "pnl_b": int(round(pnl_b)), "pnl_bb": int(round(pnl_bb)), "pnl": int(round(pnl_b + pnl_bb))})
        status, reason = status_after(k, y, target, stop, p, higher_is_better=True)
        if status == "CLOSED":
            break
    last = series[-1]
    out.update(status=status, exit_reason=reason, entry_date=d0.isoformat(), entry_Y_bp=round(y0, 2),
               target_bp=round(target, 2), stop_bp=round(stop, 2), b_notional=nb, bb_notional=round(nbb),
               pnl_per_bp_usd=round(nb * sd / 1e4), net_carry_usd_per_year=round(carry_per_year),
               pnl_usd=last["pnl"], last_mark=last["date"], days_held=len(series) - 1, series=series)
    return out


KEEP_3 = ("trade", "params_sha256", "params", "status", "exit_reason", "entry_date", "b_notional", "bb_notional",
          "pnl_per_bp_usd", "pnl_usd", "last_mark", "days_held")


def public_3(res: dict) -> dict:
    out = {k: res[k] for k in KEEP_3 if k in res}
    if "series" in res:
        out["series"] = [{"date": s["date"], "pnl": s["pnl"]} for s in res["series"]]
    return out


def chart(res: dict, key: str | None, title: str, path: Path) -> None:
    if "series" not in res:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    import pandas as pd
    s = pd.DataFrame(res["series"])
    s["date"] = pd.to_datetime(s["date"])
    fig, ax = plt.subplots(1, 2 if key else 1, figsize=(9.5, 3.1), squeeze=False)
    ax = ax[0]
    if key:
        ax[0].plot(s["date"], s[key], color="#257de0", marker="o", ms=3)
        ax[0].axhline(res["target_bp"], color="#2a9d5c", ls="--", lw=1, label=f"target {res['target_bp']:+.1f}")
        ax[0].axhline(res["stop_bp"], color="#d1495b", ls="--", lw=1, label=f"stop {res['stop_bp']:+.1f}")
        ax[0].set_title(title)
        ax[0].legend(loc="best")
    ax[-1].plot(s["date"], s["pnl"] / 1e3, color="#f47230", marker="o", ms=3)
    ax[-1].axhline(0, color="#666666", lw=0.8)
    ax[-1].set_title("Paper P&L ($000, incl. carry)" if key else title)
    for a in ax:
        loc = mdates.AutoDateLocator(maxticks=5)
        a.xaxis.set_major_locator(loc)
        a.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
    fig.tight_layout()
    CHARTS.mkdir(exist_ok=True)
    fig.savefig(path, bbox_inches="tight", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    t2, t3 = run_trade_2(), public_3(run_trade_3())
    (RESEARCH / "trade_2.json").write_text(json.dumps(t2, indent=2))
    (RESEARCH / "trade_3.json").write_text(json.dumps(t3, indent=2))
    chart(t2, "spread_bp", "2s10s Treasury spread (bp)", CHARTS / "16_trade2.png")
    chart(t3, None, "Trade 3: paper P&L ($000, incl. carry)", CHARTS / "17_trade3.png")
    for t in (t2, t3):
        print(t["trade"], t["status"], t.get("entry_date"), "P&L", t.get("pnl_usd"))
