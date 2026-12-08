"""DTCC public tape parser, on real rows from the 7 Dec 2026 cumulative CREDITS report."""
import pathlib
import sys
from datetime import date

import numpy as np
import pandas as pd
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
import dtcc  # noqa: E402

from creditengine import cds as C  # noqa: E402
from creditengine.curves import DiscountCurve  # noqa: E402

FIX = ROOT / "tests" / "fixtures" / "dtcc_cdx_sample_2026_12_07.csv"
TD = date(2026, 12, 7)


@pytest.fixture(scope="module")
def raw():
    return pd.read_csv(FIX, low_memory=False)


def test_clean_keeps_only_live_new_trades(raw):
    c = dtcc.clean(raw)
    assert set(c["Action type"]) == {"NEWT"}
    killed = set(raw.loc[raw["Action type"].isin(["EROR", "CORR"]), "Original Dissemination Identifier"].dropna()) | \
        set(raw.loc[raw["Action type"].isin(["EROR", "CORR"]), "Dissemination Identifier"].dropna())
    assert not (set(c["Dissemination Identifier"]) & killed)


def test_index_selection_is_on_the_run_5y_standard_coupon(raw):
    c = dtcc.clean(raw)
    dtcc._YC[0] = DiscountCurve.flat(TD, 0.037)
    ig = dtcc.index_trades(c, "CDX.NA.IG")
    hy = dtcc.index_trades(c, "CDX.NA.HY")
    assert set(ig["Expiration Date"]) == {"2031-12-20"} and set(hy["Expiration Date"]) == {"2031-12-20"}
    assert ig["spread_bp"].between(50, 70).all()          # IG traded ~60bp that day
    assert hy["price"].between(104, 106).all()            # HY traded ~105 that day, both notations


def test_hy_price_scale_is_confirmed_by_reported_cash(raw):
    """The decimal HY field is price / 10,000: (price - 100)% + accrued equals the cash paid."""
    c = dtcc.clean(raw)
    dtcc._YC[0] = DiscountCurve.flat(TD, 0.037)
    hy = dtcc.index_trades(c, "CDX.NA.HY")
    hy = hy[(hy["notation"] == 3) & ~hy["quoted_as_spread"] & hy["cash"].notna() & ~hy["capped"]]
    acc = C.CDS(TD, date(2031, 12, 20), 0.05, 0.3)
    acc = 0.05 * acc.accrued_days() / 360
    implied = (hy["price"] - 100) / 100 + acc
    assert np.allclose(implied, hy["cash"] / hy["notional"], atol=1e-6)


def test_engine_reproduces_ig_trade_cash_within_a_basis_point(raw):
    """Upfront from the ISDA engine at each trade's quoted spread vs the cash
    actually reported. The engine uses a Treasury curve (the market uses SOFR
    swaps), so ~1bp of notional is the expected gap."""
    yc = dtcc.curve_for(TD)
    rows, _ = dtcc.summarise(raw, TD, yc)
    ig = next(r for r in rows if r["index"] == "CDX.NA.IG")
    assert ig["cash_check_trades"] >= 5
    assert ig["cash_check_median_bp"] < 1.5


def test_summary_levels_and_options(raw):
    rows, opts = dtcc.summarise(raw, TD, dtcc.curve_for(TD))
    by = {r["index"]: r for r in rows}
    assert 55 < by["CDX.NA.IG"]["spread_bp"] < 65
    assert 300 < by["CDX.NA.HY"]["spread_bp"] < 450         # price ~105 on a 500bp coupon
    assert by["CDX.NA.HY"]["price"] == pytest.approx(105.15, abs=0.3)
    assert opts["ig_option_trades"] >= 1
