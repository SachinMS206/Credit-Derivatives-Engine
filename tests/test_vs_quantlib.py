"""Randomised cross-check against QuantLib's independent IsdaCdsEngine.

Random trade dates, maturities, term-structured hazard and discount curves,
coupons and recoveries. Skipped if QuantLib is not installed.
"""
from datetime import date, timedelta

import numpy as np
import pytest

from creditengine import dates as D
from creditengine.cds import CDS, bootstrap_hazard_curve, value
from creditengine.curves import DiscountCurve, HazardCurve

ql = pytest.importorskip("QuantLib")


def qd(d):
    return ql.Date(d.day, d.month, d.year)


def random_market(rng):
    td = date(2010, 1, 4) + timedelta(days=int(rng.integers(0, 6000)))
    ydates = [td + timedelta(days=int(x)) for x in sorted(rng.choice(np.arange(20, 11000), 12, replace=False))]
    fwd = np.clip(0.03 + np.cumsum(rng.normal(0, 0.006, 12)), -0.01, 0.09)
    t = np.array([(d - td).days / 365 for d in ydates])
    lv = -np.cumsum(fwd * np.diff(np.r_[0, t]))
    yc = DiscountCurve(td, ydates, list(lv))
    cdates = [td + timedelta(days=int(x)) for x in sorted(rng.choice(np.arange(60, 4500), 6, replace=False))]
    haz = list(np.exp(rng.normal(np.log(0.02), 1.0, 6)))
    hc = HazardCurve.from_hazards(td, cdates, haz)
    return td, yc, hc, ydates, lv, cdates, haz


def ql_curves(td, ydates, lv, cdates, haz):
    ql.Settings.instance().evaluationDate = qd(td)
    yc = ql.DiscountCurve([qd(td)] + [qd(d) for d in ydates], [1.0] + list(np.exp(lv)), ql.Actual365Fixed())
    hc = ql.HazardRateCurve([qd(td)] + [qd(d) for d in cdates], [haz[0]] + haz, ql.Actual365Fixed())
    yc.enableExtrapolation(); hc.enableExtrapolation()
    return ql.YieldTermStructureHandle(yc), ql.DefaultProbabilityTermStructureHandle(hc)


@pytest.mark.parametrize("seed", range(40))
def test_pricing_matches_quantlib(seed):
    rng = np.random.default_rng(seed)
    td, yc, hc, ydates, lv, cdates, haz = random_market(rng)
    mat = D.standard_maturity(td, int(rng.choice([1, 3, 5, 7, 10])))
    cpn, rec = float(rng.choice([0.01, 0.05])), float(rng.uniform(0.15, 0.6))
    ycq, hcq = ql_curves(td, ydates, lv, cdates, haz)
    engine = ql.IsdaCdsEngine(hcq, rec, ycq)
    trade = ql.MakeCreditDefaultSwap(qd(mat), cpn, nominal=1.0, side=ql.Protection.Buyer)
    trade.setPricingEngine(engine)
    # QuantLib observes last-period survival at payment - 1 (the ISDA C code uses
    # the maturity date); compare like with like, then check the gap is tiny.
    v = value(CDS(td, mat, cpn, rec), yc, hc, quantlib_compat=True)
    v_isda = value(CDS(td, mat, cpn, rec), yc, hc)
    assert abs(v_isda.upfront(cpn) - v.upfront(cpn)) < 1e-5  # < $100 on $10m
    assert v.protection == pytest.approx(trade.defaultLegNPV(), abs=1e-12)
    assert v.clean_pv(cpn) == pytest.approx(trade.NPV(), abs=1e-12)
    assert v.upfront(cpn) == pytest.approx(trade.fairUpfront(), abs=1e-12)


@pytest.mark.parametrize("seed", range(10))
def test_bootstrap_matches_quantlib(seed):
    rng = np.random.default_rng(100 + seed)
    td, yc, _, ydates, lv, _, _ = random_market(rng)
    tenors = [1, 2, 3, 5, 7, 10]
    mats = [D.standard_maturity(td, n) for n in tenors]
    spreads = list(np.sort(np.exp(rng.normal(np.log(0.012), 0.7, 6))))
    rec = 0.4
    ours = bootstrap_hazard_curve(td, mats, spreads, yc, rec)
    for m, s in zip(mats, spreads):  # exact repricing under our own (ISDA) engine
        assert value(CDS(td, m, s, rec), yc, ours).clean_pv(s) == pytest.approx(0.0, abs=1e-13)
    # Our curve keeps ISDA node placement (hazard nodes on the maturity dates);
    # QuantLib's helper puts them a day later, so instead of comparing nodes we
    # check that QuantLib's engine reprices every input CDS at par on our curve.
    ycq, hcq = ql_curves(td, ydates, lv, mats, list(ours.hazards()))
    engine = ql.IsdaCdsEngine(hcq, rec, ycq)
    for m, s in zip(mats, spreads):
        trade = ql.MakeCreditDefaultSwap(qd(m), s, nominal=1.0, side=ql.Protection.Buyer)
        trade.setPricingEngine(engine)
        # ISDA vs QuantLib last-period observation date: residual well under 1e-6
        assert trade.NPV() == pytest.approx(0.0, abs=1e-6)
