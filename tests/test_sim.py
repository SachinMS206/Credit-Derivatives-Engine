from datetime import date

import numpy as np
import pytest

from creditengine import dates as D
from creditengine.cds import bootstrap_hazard_curve
from creditengine.market import synthetic_ig_portfolio, usd_curve
from creditengine.sim import TrancheBook, curve_trade_mc, tranche_hedge_grid

TD = date(2026, 12, 1)


def test_curve_trade_pnl_explain_closes():
    yc = usd_curve(TD)
    ten = [1, 2, 3, 5, 7, 10]
    mats = [D.standard_maturity(TD, t) for t in ten]
    hc = bootstrap_hazard_curve(TD, mats, [0.007, 0.0095, 0.0115, 0.015, 0.0172, 0.019], yc)
    th = [((m - TD).days / 365, h) for m, h in zip(mats, hc.hazards())]
    r = curve_trade_mc(TD, yc, th, hedge="cs01", n_paths=6, horizon_weeks=8, seed=2)
    assert r.max_explain_error < 1e-6
    parts = r.carry + r.delta + r.convexity + r.default
    assert np.allclose(parts, r.pnl, atol=1e-6)
    assert r.n_short > r.n_long  # CS01-neutral flattener needs more 5y notional


def test_hedged_equity_tranche_is_spread_neutral_locally():
    yc = usd_curve(TD)
    names = synthetic_ig_portfolio(TD, yc, n=40)
    book = TrancheBook(TD, D.standard_maturity(TD, 5), [n.curve for n in names], yc)
    hr, g = tranche_hedge_grid(book, [0.98, 1.0, 1.02], [0, 1])
    assert hr > 1
    assert g[0, 1] == pytest.approx(0.0, abs=1e-6)
    assert abs(g[0, 0]) < 2e3 and abs(g[0, 2]) < 2e3      # tiny for small moves (delta-neutral)
    assert g[1, 1] > 0                                     # idiosyncratic default: long-protection equity wins
