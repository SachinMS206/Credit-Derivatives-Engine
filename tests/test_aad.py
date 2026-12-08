"""AAD risk: same PV as the ISDA engine, derivatives equal to fine finite differences."""
from datetime import date

import numpy as np
import pytest

jax = pytest.importorskip("jax")

from creditengine import aad  # noqa: E402
from creditengine import cds as C  # noqa: E402
from creditengine import dates as D
from creditengine.curves import DiscountCurve  # noqa: E402

TD = date(2026, 12, 8)
MATS = [D.standard_maturity(TD, y) for y in (1, 2, 3, 5, 7, 10)]
SPREADS = [0.006, 0.008, 0.010, 0.013, 0.015, 0.017]


def _fd_bucketed(cds, yc, eps=1e-7):
    base = C.value(cds, yc, C.bootstrap_hazard_curve(TD, MATS, SPREADS, yc, cds.recovery)).clean_pv(cds.coupon)
    out = []
    for i in range(len(SPREADS)):
        up, dn = list(SPREADS), list(SPREADS)
        up[i] += eps
        dn[i] -= eps
        pu = C.value(cds, yc, C.bootstrap_hazard_curve(TD, MATS, up, yc, cds.recovery)).clean_pv(cds.coupon)
        pd_ = C.value(cds, yc, C.bootstrap_hazard_curve(TD, MATS, dn, yc, cds.recovery)).clean_pv(cds.coupon)
        out.append((pu - pd_) / (2 * eps) * 1e-4)
    return np.array(out), base


@pytest.mark.parametrize("years,coupon", [(2, 0.01), (4, 0.05), (10, 0.01)])
def test_pv_and_bucketed_cs01_match_engine(years, coupon):
    yc = DiscountCurve.flat(TD, 0.035)
    cds = C.CDS(TD, D.standard_maturity(TD, years), coupon, 0.4)
    r = aad.bucketed_cs01(cds, yc, MATS, SPREADS)
    fd, base = _fd_bucketed(cds, yc)
    assert r.pv == pytest.approx(base, abs=1e-15)
    assert np.allclose(r.bucketed_cs01, fd, rtol=1e-6, atol=1e-12)


def test_book_matches_single_trade_path():
    yc = DiscountCurve.flat(TD, 0.035)
    rng = np.random.default_rng(5)
    trades = [C.CDS(TD, D.standard_maturity(TD, int(rng.integers(1, 11))), float(rng.choice([0.01, 0.05])), 0.4)
              for _ in range(25)]
    pv, cs = aad.book_bucketed_cs01(trades, yc, MATS, SPREADS)
    for k in (0, 7, 24):
        single = aad.bucketed_cs01(trades[k], yc, MATS, SPREADS)
        assert pv[k] == pytest.approx(single.pv, abs=1e-15)
        assert np.allclose(cs[k], single.bucketed_cs01, rtol=1e-10, atol=1e-15)


def test_hazard_gradient_matches_finite_difference():
    yc = DiscountCurve.flat(TD, 0.035)
    cds = C.CDS(TD, D.standard_maturity(TD, 5), 0.01, 0.4)
    hc = C.bootstrap_hazard_curve(TD, MATS, SPREADS, yc, 0.4)
    h = np.asarray(hc.hazards())
    pl = aad.plan(cds, yc, MATS)
    g = np.asarray(jax.grad(aad.clean_pv)(h, pl, 0.01))
    eps = 1e-7
    for j in range(len(h)):
        hu, hd = h.copy(), h.copy()
        hu[j] += eps
        hd[j] -= eps
        fd = (float(aad.clean_pv(hu, pl, 0.01)) - float(aad.clean_pv(hd, pl, 0.01))) / (2 * eps)
        assert g[j] == pytest.approx(fd, rel=1e-6, abs=1e-12)
