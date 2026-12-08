"""Structural models: closed forms checked against independent calculations."""
from datetime import date

import numpy as np
import pytest

from creditengine import cds as C
from creditengine.curves import DiscountCurve
from creditengine.structural import (CreditGrades, hazard_curve_from_survival,
                                     merton_equity, merton_fit, merton_survival)


def test_merton_fit_reprices_equity_and_vol():
    E, sE, D_, T, r = 30.0, 0.40, 60.0, 5.0, 0.04
    f = merton_fit(E, sE, D_, T, r)
    E2, d1, _ = merton_equity(f.asset_value, f.asset_vol, D_, T, r)
    assert E2 == pytest.approx(E, rel=1e-10)
    # the volatility equation sigma_E E = N(d1) sigma_V V
    from scipy.stats import norm
    assert norm.cdf(d1) * f.asset_vol * f.asset_value == pytest.approx(sE * E, rel=1e-10)
    # balance sheet: V = E + B, and B is below riskless debt
    B = f.asset_value - E
    assert 0 < B < D_ * np.exp(-r * T)


def test_merton_default_prob_rises_with_debt_and_spread_with_vol():
    # Holding equity value and equity vol fixed, more debt means more default
    # risk, but the yield spread need not rise (the fitted asset vol falls):
    # a known Merton artefact, so only the default probability is tested.
    pds = [merton_fit(30, 0.40, d, 5, 0.04).default_prob for d in (40, 60, 80, 100)]
    assert all(a < b for a, b in zip(pds, pds[1:]))
    sp = [merton_fit(30, v, 60, 5, 0.04).spread for v in (0.3, 0.4, 0.6)]
    assert all(a < b for a, b in zip(sp, sp[1:]))


def test_merton_survival_matches_default_prob():
    f = merton_fit(30, 0.40, 60, 5, 0.04)
    assert merton_survival(f, 60, 0.04, 5.0) == pytest.approx(1 - f.default_prob, abs=1e-12)


@pytest.mark.parametrize("T", [1.0, 3.0, 5.0, 10.0])
@pytest.mark.parametrize("S,sig,Dps", [(30, 0.40, 40), (10, 0.80, 60), (100, 0.25, 20)])
def test_creditgrades_closed_form_equals_numerical_integration(T, S, sig, Dps):
    cg = CreditGrades(S, sig, Dps)
    assert cg.spread(T, 0.04, 0.4) == pytest.approx(cg.spread_numeric(T, 0.04, 0.4), rel=1e-7)


def test_creditgrades_survival_by_monte_carlo():
    """First-passage of log-assets through an uncertain barrier, with a
    Brownian-bridge correction for crossings between monitoring dates."""
    cg = CreditGrades(30, 0.40, 40)
    rng = np.random.default_rng(7)
    n, steps, T = 100_000, 250, 5.0
    dt = T / steps
    s = cg.sigma
    # barrier in log space, relative to V0 = S + L_bar D
    L = cg.L_bar * np.exp(cg.lam * rng.standard_normal(n) - cg.lam ** 2 / 2)
    b = np.log(L * cg.D / (cg.S + cg.L_bar * cg.D))
    x = np.zeros(n)
    alive = x > b
    for _ in range(steps):
        x1 = x - 0.5 * s * s * dt + s * np.sqrt(dt) * rng.standard_normal(n)
        p_cross = np.exp(-2 * np.clip(x - b, 0, None) * np.clip(x1 - b, 0, None) / (s * s * dt))
        alive &= (x1 > b) & (rng.random(n) > p_cross)
        x = x1
    mc = alive.mean()
    se = np.sqrt(mc * (1 - mc) / n)
    # The closed form is the published approximation (it replaces the random
    # barrier by a time shift); it agrees with simulation to well under 1%.
    assert abs(mc - float(cg.survival(T))) < max(4 * se, 0.006)


def test_creditgrades_short_end_is_positive():
    """The point of the uncertain barrier: short-dated spreads are not zero."""
    cg = CreditGrades(30, 0.40, 40)
    assert cg.survival(0.0) < 1.0
    assert cg.spread(0.25, 0.04) > 20e-4


def test_creditgrades_implied_debt_roundtrip():
    Dps = CreditGrades.implied_debt(30, 0.40, 0.0250, 5.0, 0.04)
    assert CreditGrades(30, 0.40, Dps).spread(5.0, 0.04) == pytest.approx(0.0250, rel=1e-9)


def test_hazard_curve_from_creditgrades_prices_through_isda_engine():
    """The ISDA engine on the bridged hazard curve reproduces the model's
    protection and premium legs (quarterly ACT/360 coupons vs continuous)."""
    td = date(2026, 12, 8)
    yc = DiscountCurve.flat(td, 0.04)
    cg = CreditGrades(30, 0.40, 40)
    mat = date(2031, 12, 20)
    nodes = [date(2027 + k // 4, (3, 6, 9, 12)[k % 4], 20) for k in range(44)]
    hc = hazard_curve_from_survival(td, nodes, cg.survival)
    cds = C.CDS(td, mat, 0.01, 0.4)
    isda_par = C.value(cds, yc, hc).par_spread()
    # like-for-like continuous-premium spread on the same (renormalised) survival curve
    T = (mat - td).days / 365.0
    t = np.linspace(0.0, T, 20001)
    P = cg.survival(t) / cg.survival(0.0)
    prot = 0.6 * np.sum(np.exp(-0.04 * 0.5 * (t[1:] + t[:-1])) * -np.diff(P))
    ann = np.trapezoid(np.exp(-0.04 * t) * P, t)
    # ISDA pays ACT/360 quarterly coupons, so its par spread sits ~365/360 below
    assert isda_par == pytest.approx(prot / ann * 360 / 365, rel=0.01)
