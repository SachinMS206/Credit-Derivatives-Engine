"""Reconciliation against published ISDA / Markit reference values.

Sources: the ISDA CDS Standard Model test grid (cdsmodel.com) and Markit
calculator outputs, as reproduced in QuantLib's test suite. Our code shares
no code with either; only the inputs and expected outputs are taken.
"""
from datetime import date

import numpy as np
import pytest

from creditengine.cds import CDS, HazardCurve, flat_hazard_from_spread, quoted_spread_to_upfront, value
from creditengine.curves import CurveInstruments, Deposit, Swap, bootstrap_discount_curve

TD_2009 = date(2009, 5, 21)
USD_2009 = CurveInstruments(
    TD_2009,
    [Deposit(m, r) for m, r in zip([1, 2, 3, 6, 9, 12],
                                   [0.003081, 0.005525, 0.007163, 0.012413, 0.014, 0.015488])],
    [Swap(y, r) for y, r in zip([2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 20, 25, 30],
                                [0.011907, 0.01699, 0.021198, 0.02444, 0.026937, 0.028967, 0.030504,
                                 0.031719, 0.03279, 0.034535, 0.036217, 0.036981, 0.037246, 0.037605])],
)
TERMS = [date(2010, 6, 20), date(2011, 6, 20), date(2012, 6, 20), date(2016, 6, 20), date(2019, 6, 20)]
MARKIT = [-97798.29358, -97776.11889, 914971.5977, 894985.6298, -186921.3594, -186839.8148,
          1646623.672, 1579803.626, -274298.9203, -274122.4725, 2279730.93, 2147972.527,
          -592420.2297, -591571.2294, 3993550.206, 3545843.418, -797501.1422, -795915.9787,
          4702034.688, 4042340.999]
CASES = [(T, s, R) for T in TERMS for s in (0.001, 0.1) for R in (0.2, 0.4)]


@pytest.fixture(scope="module")
def yc2009():
    return bootstrap_discount_curve(USD_2009)


@pytest.mark.parametrize("case,expected", list(zip(CASES, MARKIT)))
def test_markit_upfront_grid(yc2009, case, expected):
    T, s, R = case
    up = quoted_spread_to_upfront(TD_2009, T, s, 0.01, yc2009, R) * 1e7
    assert up == pytest.approx(expected, abs=0.01)  # one cent on $10m


@pytest.mark.parametrize("td,expected", [
    (date(2009, 3, 18), 24166.67), (date(2009, 3, 19), 0.0), (date(2009, 3, 20), 277.78),
    (date(2009, 3, 23), 1111.11), (date(2009, 6, 19), 25555.56), (date(2009, 6, 20), 25833.33),
    (date(2009, 6, 21), 0.0), (date(2009, 6, 22), 277.78), (date(2014, 6, 18), 25277.78),
    (date(2014, 6, 19), 25555.56)])
def test_isda_accrual_rebate(td, expected):
    c = CDS(td, date(2014, 6, 20), 0.01)
    assert 1e7 * 0.01 * c.accrued_days() / 360 == pytest.approx(expected, abs=0.01)


def test_markit_eur_2021_reconciliation():
    td = date(2021, 7, 26)
    ci = CurveInstruments(
        td,
        [Deposit(m, r) for m, r in zip([1, 3, 6, 12], [-0.0056, -0.00544, -0.00519, -0.00493])],
        [Swap(y, r, 12) for y, r in zip([2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 20, 30],
                                        [-0.00482, -0.00442, -0.00399, -0.00352, -0.00297, -0.00237,
                                         -0.00176, -0.00114, -0.00054, 0.00057, 0.00188, 0.00294, 0.00282])])
    yc = bootstrap_discount_curve(ci)
    T = date(2026, 6, 20)
    h = flat_hazard_from_spread(td, T, 0.006713, yc, 0.4)
    v = value(CDS(td, T, 0.01), yc, HazardCurve.flat(td, h))
    assert v.clean_pv(0.01) * 1e6 == pytest.approx(-16070.7, abs=0.1)
    assert v.accrual_frac * 0.01 * 1e6 == pytest.approx(1000.0, abs=1e-9)


def test_discount_curve_reprices_inputs(yc2009):
    from creditengine import dates as D
    spot = D.add_business_days(TD_2009, 2)
    for dep in USD_2009.deposits:
        end = D.modified_following(D.add_months(spot, dep.months))
        tau = (end - spot).days / 360
        assert yc2009.df(spot) / yc2009.df(end) - 1 == pytest.approx(dep.rate * tau, abs=1e-13)


def test_isda_observation_convention_fits_markit_better(yc2009):
    """The ISDA C code observes last-period survival on the maturity date;
    QuantLib uses payment date - 1. Markit's grid sides with the C code."""
    from scipy.optimize import brentq

    def worst(compat):
        err = 0.0
        for (T, s, R), m in zip(CASES, MARKIT):
            c = CDS(TD_2009, T, s, R)
            h = brentq(lambda h, c=c, s=s: value(c, yc2009, HazardCurve.flat(TD_2009, h), quantlib_compat=compat).clean_pv(s),
                       1e-10, 10, xtol=1e-15)
            u = value(CDS(TD_2009, T, 0.01, R), yc2009, HazardCurve.flat(TD_2009, h),
                      quantlib_compat=compat).upfront(0.01) * 1e7
            err = max(err, abs(u - m))
        return err

    isda, ql_style = worst(False), worst(True)
    assert isda < 0.001 and ql_style > 3 * isda


def test_bucketed_cs01_sums_to_parallel_and_hedges():
    from creditengine import dates as D
    from creditengine.cds import bucketed_cs01, hedge_notionals, risk
    from creditengine.curves import DiscountCurve
    td = date(2026, 12, 1)
    yc = DiscountCurve.flat(td, 0.045)
    mats = [D.standard_maturity(td, n) for n in (1, 3, 5, 7, 10)]
    sp = [0.006, 0.009, 0.012, 0.0135, 0.015]
    trade = CDS(td, D.standard_maturity(td, 6), 0.01)          # off-the-run 6y
    bk = bucketed_cs01(trade, yc, mats, sp)
    par = risk(trade, yc, mats, sp).cs01
    assert sum(bk) == pytest.approx(par, rel=2e-3)            # buckets add up (to second order)
    assert bk[2] > 0 and bk[3] > 0 and abs(bk[0]) < bk[2]      # risk sits in the 5y and 7y buckets
    h = hedge_notionals(trade, yc, mats, sp)
    # hedged book has (near) zero risk in every bucket
    resid = np.array(bk) + sum(n * np.array(bucketed_cs01(CDS(td, m, s), yc, mats, sp)) for n, m, s in zip(h, mats, sp))
    assert np.abs(resid).max() < 1e-12


def test_usny_calendar_and_default_unchanged():
    from datetime import date as _d

    from creditengine import dates as D
    assert D.is_business_day(_d(2026, 11, 26))                    # default: ISDA weekends-only
    with D.calendar_context("usny"):
        assert not D.is_business_day(_d(2026, 11, 26))            # Thanksgiving
        assert not D.is_business_day(_d(2026, 1, 19))             # MLK day
        assert D.is_business_day(_d(2026, 7, 3))                  # Saturday 4 July: Fedwire open on the Friday
        assert not D.is_business_day(_d(2027, 7, 5))              # Sunday 4 July observed Monday
        assert D.add_business_days(_d(2026, 11, 25), 1) == _d(2026, 11, 27)
    assert D.is_business_day(_d(2026, 11, 26))
