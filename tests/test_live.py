"""Live layer on the committed FRED snapshot."""
from datetime import date
from pathlib import Path

import numpy as np
import pytest

from creditengine import dates as D
from creditengine.live import UST_COLS, build_live, load_csv, treasury_curve

DATA = Path(__file__).resolve().parents[1] / "data"
pytestmark = pytest.mark.skipif(not (DATA / "fred.csv").exists(), reason="no market data snapshot")


def test_treasury_curve_reprices_par_yields():
    yld = {"ust_1m": 4.3, "ust_3m": 4.32, "ust_6m": 4.5, "ust_1y": 4.6, "ust_2y": 4.7, "ust_3y": 4.72,
           "ust_5y": 4.76, "ust_7y": 4.83, "ust_10y": 4.93, "ust_20y": 5.35, "ust_30y": 5.31}
    asof = date(2026, 11, 30)
    yc = treasury_curve(asof, yld)
    spot = D.add_business_days(asof, 2)
    for col, n, kind in UST_COLS:
        if kind != "swap":
            continue
        end = D.modified_following(D.add_months(spot, 12 * n))
        sched = sorted(D.add_months(spot, 12 * n - 6 * k) for k in range(2 * n + 1))
        adj = [spot] + [D.modified_following(x) for x in sched[1:]]
        ann = sum(D.yearfrac_30360(a, b) * yc.df(b) for a, b in zip(adj[:-1], adj[1:]))
        assert yld[col] / 100 * ann == pytest.approx(yc.df(spot) - yc.df(end), abs=1e-12)


def test_build_live_on_snapshot():
    out = build_live()
    for k in ("IG", "HY"):
        c = out[k]["contract"]
        assert 0 < out[k]["spread_used_bp"] < 3000
        assert c["cs01_per_10mm"] > 0 and c["jtd_per_10mm"] > 0
        rows = c["options"]["rows"]
        assert rows[0]["payer_bp"] > rows[1]["payer_bp"] > rows[2]["payer_bp"]   # payer falls with strike
    assert np.all(np.diff([out["zero_rates_pct"][k] for k in ("1", "2")]) > -1)
