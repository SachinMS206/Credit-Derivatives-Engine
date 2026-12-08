"""Write Trade 1's result up automatically when it closes (or is voided).

    python research/trade_1_report.py -> research/TRADE_1_RESULT.md  (only once the trade is CLOSED or VOID)

Runs every weekday after the tracker. While the trade is open it does nothing,
so the write-up cannot be drafted, or edited, with knowledge of the outcome:
it is generated from the tracker's own records the day the exit rule fires.
The verdict is mechanical (which rule fired, and the P&L), and the attribution
splits P&L into the HY leg, the IG leg and carry, on the registered proxy
marks and, where available, at real traded CDX levels.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "research" / "TRADE_1_RESULT.md"


def _usd(x: float) -> str:
    return f"-${abs(x):,.0f}" if x < 0 else f"${x:,.0f}"


def report(t: dict, shadow: dict | None = None) -> str | None:
    if t.get("status") == "VOID":
        return (f"# Trade 1 result: void\n\nOn {t['entry_date']} the residual X was {t['entry_X_bp']:+.1f}bp, below the "
                f"registered threshold of {t['params']['void_below_X_bp']:+.1f}bp, so the trade was never entered, as "
                "the pre-registration required. No P&L.\n")
    if t.get("status") != "CLOSED":
        return None
    s = t["series"]
    p = t["params"]
    last = s[-1]
    carry = (p["hy_coupon_bp"] / 1e4 * t["hy_notional"] - p["ig_coupon_bp"] / 1e4 * t["ig_notional"])
    from datetime import date
    days = (date.fromisoformat(last["date"]) - date.fromisoformat(t["entry_date"])).days
    carry_usd = carry * days / 360
    pnl = [r["pnl"] for r in s]
    peak, mdd = pnl[0], 0
    for v in pnl:
        peak = max(peak, v)
        mdd = min(mdd, v - peak)
    reason = {"target": "the target was reached (X at or below the registered target)",
              "stop": "the stop was hit (X widened one standard deviation against the entry)",
              "time": "the 60-trading-day time stop expired"}[t["exit_reason"]]
    verdict = "made money" if t["pnl_usd"] > 0 else "lost money" if t["pnl_usd"] < 0 else "broke even"
    lines = [
        "# Trade 1 result",
        "",
        f"**Closed on {last['date']} because {reason}. The trade {verdict}: {_usd(t['pnl_usd'])} including carry, "
        f"after {t['days_held']} trading days.**",
        "",
        "Generated automatically by `research/trade_1_report.py` from the tracker's records on the day the exit rule fired; "
        "the rules were hash-locked before entry ([TRADE_1.md](TRADE_1.md)).",
        "",
        "| | Entry | Exit |",
        "|---|---|---|",
        f"| Date | {t['entry_date']} | {last['date']} |",
        f"| CDX IG proxy (ICE OAS) | {t['entry_ig_bp']:.1f}bp | {last['ig_bp']:.1f}bp |",
        f"| CDX HY proxy (ICE OAS) | {t['entry_hy_bp']:.1f}bp | {last['hy_bp']:.1f}bp |",
        f"| Residual X = HY - {p['beta']} x IG | {t['entry_X_bp']:+.1f}bp | {last['X_bp']:+.1f}bp |",
        f"| Target / stop | {t['target_X_bp']:+.1f}bp / {t['stop_X_bp']:+.1f}bp | |",
        "",
        "**P&L attribution (registered proxy marks)**",
        "",
        "| Component | P&L |",
        "|---|---|",
        f"| HY leg (sold ${t['hy_notional'] / 1e6:.0f}m protection), incl. its coupon | {_usd(last['pnl_hy'])} |",
        f"| IG leg (bought ${t['ig_notional'] / 1e6:.1f}m protection), incl. its coupon | {_usd(last['pnl_ig'])} |",
        f"| of which net carry over {days} calendar days | {_usd(carry_usd)} |",
        f"| **Total** | **{_usd(t['pnl_usd'])}** |",
        f"| Worst drawdown from a P&L peak while open | {_usd(mdd)} |",
        "",
    ]
    marks = (shadow or {}).get("marks") or []
    if marks:
        m = marks[-1]
        lines += [
            "**At real traded CDX levels (DTCC tape)**",
            "",
            f"The same positions marked at the notional-weighted average levels CDX actually traded at: {_usd(m['pnl'])} "
            f"on {m['date']}, against {_usd(m['pnl_proxy']) if m.get('pnl_proxy') is not None else 'n/a'} on the proxy marks. "
            "The difference is the cost of having registered the rules on bond-spread proxies.",
            "",
        ]
    lines += [
        "**What it does and does not show**",
        "",
        "One trade is a single draw, not evidence of skill or of its absence. What it does show is the process: a view "
        "turned into a CS01-sized, beta-neutral position by the engine, with entry, exit and sizing fixed in advance and "
        "the result published whichever way it went.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    t = json.loads((ROOT / "research" / "trade_1.json").read_text())
    sp = ROOT / "research" / "trade_1_cdx.json"
    shadow = json.loads(sp.read_text()) if sp.exists() else None
    r = report(t, shadow)
    if r is None:
        print("Trade 1 still", t.get("status"), "- no report yet")
        return
    OUT.write_text(r)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
