import sys
from datetime import date
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from bond_cds_basis import bond_spread, coupon_dates  # noqa: E402

from creditengine.curves import DiscountCurve  # noqa: E402

ASOF, MAT = date(2026, 7, 31), date(2031, 7, 31)


def test_coupon_dates():
    d = coupon_dates(MAT, ASOF)
    assert len(d) == 10 and d[0] == MAT and min(d) > ASOF


def test_spread_is_zero_on_the_curve_and_recovers_a_known_bump():
    import math
    yc = DiscountCurve.flat(ASOF, 0.04)
    for s in (0.0, 0.02):
        p = 100 * sum((0.025 + (d == MAT)) * yc.df(d) * math.exp(-s * (d - ASOF).days / 365.25) for d in coupon_dates(MAT, ASOF))
        assert bond_spread(p, 0.05, MAT, ASOF, yc) == pytest.approx(1e4 * s, abs=2.0)


def test_lower_price_means_wider_spread():
    yc = DiscountCurve.flat(ASOF, 0.04)
    assert bond_spread(90, 0.05, MAT, ASOF, yc) > bond_spread(95, 0.05, MAT, ASOF, yc)
