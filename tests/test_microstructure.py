"""Roll detection and liquidity stats on a synthetic tape with a known roll."""
import pathlib
import sys

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research"))
import cdx_microstructure as M  # noqa: E402


def tape():
    rows = []
    days = pd.bdate_range("2026-09-14", "2026-10-02")
    for k, d in enumerate(days):
        share_new = 0.0 if d < pd.Timestamp("2026-09-21") else min(1.0, 0.5 + 0.1 * (k - 5))
        for m, sh, lvl in (("2031-06-20", 1 - share_new, 55.0), ("2031-12-20", share_new, 58.0)):
            n = int(round(sh * 10))
            for j in range(n):
                rows.append({"date": d.date().isoformat(), "ts": f"{d.date()}T{14 + j % 6:02d}:00:00Z",
                             "index": "CDX.NA.IG", "maturity": m, "spread_bp": lvl, "price": None,
                             "notional": 50e6, "capped": j == 0, "block": j < 2, "same_day": True})
    t = pd.DataFrame(rows)
    t["ts"] = pd.to_datetime(t["ts"], utc=True)
    t["level"] = t["spread_bp"]
    return t


def test_roll_is_detected_with_spread_and_migration():
    t = tape()
    otr = M.on_the_run(t)
    rl = M.rolls(t, otr)
    assert len(rl) == 1
    r = rl[0]
    assert (r["old_maturity"], r["new_maturity"]) == ("2031-06-20", "2031-12-20")
    assert r["roll_date"] >= "2026-09-21"
    assert r["median_roll_spread_after_roll"] == 3.0          # 58 - 55
    assert r["first_day_new_series_80pct_of_volume"] is not None


def test_liquidity_uses_on_the_run_only():
    t = tape()
    liq = M.liquidity(t, M.on_the_run(t))["CDX.NA.IG"]
    assert liq["trade_size_mm"]["median"] == 50.0
    assert 0 < liq["share_block_trades"] < 1
    assert abs(sum(liq["volume_by_NY_hour_pct"].values()) - 100) < 0.5
