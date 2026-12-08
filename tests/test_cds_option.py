"""Single-name CDS options: parity, limits, implied vol, and QuantLib."""
from datetime import date

import numpy as np
import pytest

from creditengine.cds_option import (black_cds_option, forward_cds, implied_vol,
                                     year_fraction)
from creditengine.curves import DiscountCurve, HazardCurve

TD, EX, MAT = date(2026, 12, 8), date(2027, 3, 20), date(2031, 12, 20)


def market(h=0.02, r=0.04):
    return DiscountCurve.flat(TD, r), HazardCurve.flat(TD, h)


def test_put_call_parity():
    yc, hc = market()
    f = forward_cds(TD, EX, MAT, yc, hc)
    te = year_fraction(TD, EX)
    for K in (0.006, 0.012, 0.02):
        p = black_cds_option(f, K, 0.6, te, payer=True).premium
        r = black_cds_option(f, K, 0.6, te, payer=False).premium
        assert p - r == pytest.approx(f.annuity * (f.spread - K), abs=1e-14)


def test_zero_vol_is_intrinsic_and_vega_positive():
    yc, hc = market()
    f = forward_cds(TD, EX, MAT, yc, hc)
    te = year_fraction(TD, EX)
    K = 0.010
    assert black_cds_option(f, K, 1e-8, te).premium == pytest.approx(f.annuity * (f.spread - K), rel=1e-6)
    assert black_cds_option(f, K, 0.4, te).vega > 0


def test_implied_vol_roundtrip():
    yc, hc = market(0.03)
    f = forward_cds(TD, EX, MAT, yc, hc)
    te = year_fraction(TD, EX)
    for v in (0.2, 0.5, 1.0):
        for K in (0.01, 0.018, 0.03):
            prem = black_cds_option(f, K, v, te).premium
            assert implied_vol(f, K, prem, te) == pytest.approx(v, rel=1e-6)


def test_non_knockout_payer_adds_front_end_protection():
    yc, hc = market(0.05)
    f = forward_cds(TD, EX, MAT, yc, hc)
    te = year_fraction(TD, EX)
    ko = black_cds_option(f, 0.03, 0.5, te).premium
    nko = black_cds_option(f, 0.03, 0.5, te, knockout=False).premium
    assert nko - ko == pytest.approx(0.6 * (1 - hc.survival(EX)) * yc.df(EX), rel=1e-12)


def test_forward_spread_is_flat_hazard_credit_triangle():
    yc, hc = market(0.02)
    f = forward_cds(TD, EX, MAT, yc, hc)
    # ACT/360 coupons on a flat hazard: forward par ~ h (1-R) * 360/365
    assert f.spread == pytest.approx(0.02 * 0.6 * 360 / 365, rel=0.01)


ql = pytest.importorskip("QuantLib")


@pytest.mark.parametrize("h", [0.01, 0.02, 0.05])
@pytest.mark.parametrize("K_rel", [0.7, 1.0, 1.4])
@pytest.mark.parametrize("vol", [0.3, 0.6])
def test_matches_quantlib_black_cds_option(h, K_rel, vol):
    qd = lambda d: ql.Date(d.day, d.month, d.year)  # noqa: E731
    yc, hc = market(h)
    f = forward_cds(TD, EX, MAT, yc, hc)
    te = year_fraction(TD, EX)
    K = K_rel * f.spread
    mine = black_cds_option(f, K, vol, te)

    ql.Settings.instance().evaluationDate = qd(TD)
    ycq = ql.YieldTermStructureHandle(ql.FlatForward(qd(TD), 0.04, ql.Actual365Fixed(), ql.Continuous))
    hcq = ql.DefaultProbabilityTermStructureHandle(
        ql.FlatHazardRate(qd(TD), ql.QuoteHandle(ql.SimpleQuote(h)), ql.Actual365Fixed()))
    # a forward CDS that starts accruing at expiry (the CDS2015 rule would backdate it a quarter)
    sched = ql.Schedule(qd(EX), qd(MAT), ql.Period(3, ql.Months), ql.WeekendsOnly(), ql.Following,
                        ql.Unadjusted, ql.DateGeneration.Forward, False)
    cds = ql.CreditDefaultSwap(ql.Protection.Buyer, 1.0, K, sched, ql.Following, ql.Actual360(),
                               True, True, qd(EX))
    cds.setPricingEngine(ql.MidPointCdsEngine(hcq, 0.4, ycq))
    opt = ql.CdsOption(cds, ql.EuropeanExercise(qd(EX)), True)
    opt.setPricingEngine(ql.BlackCdsOptionEngine(hcq, 0.4, ycq, ql.QuoteHandle(ql.SimpleQuote(vol))))
    # different underlying engines (ISDA exact vs QuantLib midpoint) and date rolls:
    assert mine.forward_spread == pytest.approx(cds.fairSpread(), abs=0.5e-4)   # within 0.5bp
    # premiums agree within 2%, or within one vol point where the option is far
    # out of the money and the small forward difference is amplified
    assert abs(mine.premium - opt.NPV()) < max(0.02 * opt.NPV(), 0.01 * mine.vega)
