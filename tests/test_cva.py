"""CVA on a bought CDS: semi-analytic integral vs direct copula simulation."""
import numpy as np
import pytest

from creditengine.cva import cva_monte_carlo, cva_semi_analytic, risk_free_par

COUPON = 0.01  # standard 100bp running coupon; the reference trades wider, so the buyer is in the money


@pytest.mark.parametrize("rho", [-0.3, 0.0, 0.4, 0.8])
def test_semi_analytic_matches_monte_carlo(rho):
    a = cva_semi_analytic(5.0, 0.02, 0.015, rho, coupon=COUPON)
    m = cva_monte_carlo(5.0, 0.02, 0.015, rho, coupon=COUPON, n_paths=80_000, seed=3)
    assert a.cva == pytest.approx(m.cva, abs=4 * m.std_err + 1e-6)


def test_independent_defaults_at_par_cost_nothing():
    """Flat hazards and a new trade at par: the contract stays at zero MTM, so
    with independent defaults there is nothing to lose."""
    assert cva_semi_analytic(5.0, 0.02, 0.015, 0.0).cva == pytest.approx(0.0, abs=1e-10)


def test_wrong_way_risk_increases_cva():
    vals = [cva_semi_analytic(5.0, 0.02, 0.015, rho, coupon=COUPON).cva for rho in (-0.5, 0, 0.3, 0.6, 0.9)]
    assert all(a < b for a, b in zip(vals, vals[1:]))


def test_cva_bounded_by_counterparty_loss_of_full_protection():
    """Can never lose more than (1-R_C) x P(C defaults first) x (1-R_ref)."""
    T, hR, hC = 5.0, 0.02, 0.015
    a = cva_semi_analytic(T, hR, hC, 0.95, coupon=COUPON)
    assert 0 < a.cva < 0.6 * (1 - np.exp(-hC * T)) * 0.6


def test_risk_free_par_is_credit_triangle():
    # flat hazard, continuous premium: par spread = h (1 - R) exactly
    assert risk_free_par(5.0, 0.02, 0.04, 0.4) == pytest.approx(0.012, rel=1e-6)
