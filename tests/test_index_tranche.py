from datetime import date

import numpy as np
import pytest

from creditengine import dates as D
from creditengine.cds import CDS, quoted_spread_to_upfront, value
from creditengine.index import IndexOption, basis, black_on_spread, intrinsic_upfront, pedersen, skew_adjust
from creditengine.market import synthetic_ig_portfolio, usd_curve
from creditengine.tranche import (Portfolio, base_correlations, compound_correlation, default_count_distribution,
                                  default_count_distribution_mixture, default_count_distribution_t,
                                  lhp_expected_tranche_loss, mc_default_counts, price_with_base_correlation,
                                  tranche_value)

TD = date(2026, 12, 1)


@pytest.fixture(scope="module")
def mkt():
    yc = usd_curve(TD)
    names = synthetic_ig_portfolio(TD, yc)
    m5 = D.standard_maturity(TD, 5)
    return yc, names, m5, Portfolio(TD, m5, [n.curve for n in names])


def test_homogeneous_index_equals_single_name(mkt):
    """An index of identical names is worth exactly one of them."""
    yc, names, m5, _ = mkt
    same = [type(names[0])(n.ticker, n.spreads, 0.4, names[0].curve, n.weight) for n in names]
    single = value(CDS(TD, m5, 0.01), yc, names[0].curve).upfront(0.01)
    assert intrinsic_upfront(same, TD, m5, 0.01, yc) == pytest.approx(single, abs=1e-14)


def test_skew_adjustment_reprices_every_maturity(mkt):
    yc, names, _, _ = mkt
    mats = [D.standard_maturity(TD, n) for n in (3, 5, 7, 10)]
    quotes = [0.0032, 0.0050, 0.0066, 0.0080]
    curves, alphas = skew_adjust(names, TD, mats, quotes, 0.01, yc)
    for m, q in zip(mats, quotes):
        assert intrinsic_upfront(names, TD, m, 0.01, yc, curves) == pytest.approx(
            quoted_spread_to_upfront(TD, m, q, 0.01, yc), abs=1e-12)
    assert all(0.2 < a < 5 for a in alphas)


def test_basis_sign(mkt):
    yc, names, m5, _ = mkt
    b = basis(names, TD, m5, 0.01, yc, 0.0060)
    assert b.intrinsic_spread < 0.0060 and b.basis_bp > 0


def test_index_option_put_call_parity_and_limits(mkt):
    yc, _, m5, _ = mkt
    opt = IndexOption(TD, date(2027, 3, 17), m5, 0.0055, 0.01)
    ov = pedersen(opt, yc, 0.0050, 0.45)
    assert ov.payer - ov.receiver == pytest.approx(yc.df(opt.expiry) * (ov.forward_adj - ov.strike_value), abs=1e-12)
    # near-zero vol: option value = discounted intrinsic of the forward
    lo = pedersen(opt, yc, 0.0050, 1e-4)
    assert lo.payer == pytest.approx(yc.df(opt.expiry) * max(lo.forward_adj - lo.strike_value, 0), abs=1e-7)
    # front-end protection makes the payer worth more than the naive Black price
    assert ov.payer > black_on_spread(opt, yc, 0.0050, 0.45)[0]
    # monotone in vol and strike
    assert pedersen(opt, yc, 0.0050, 0.6).payer > ov.payer
    opt2 = IndexOption(TD, date(2027, 3, 17), m5, 0.0065, 0.01)
    assert pedersen(opt2, yc, 0.0050, 0.45).payer < ov.payer


def test_recursion_matches_monte_carlo(mkt):
    _, _, _, pf = mkt
    exact = default_count_distribution(pf.pd, 0.3)
    mc = mc_default_counts(pf.pd, 0.3, 200_000, seed=3)
    assert np.abs(exact[-1] - mc[-1]).max() < 3e-3
    # each name's marginal is preserved: E[#defaults] = sum of PDs
    assert exact[-1] @ np.arange(exact.shape[1]) == pytest.approx(pf.pd[-1].sum(), rel=1e-9)


def test_t_copula_semi_analytic_matches_mc(mkt):
    _, _, _, pf = mkt
    exact = default_count_distribution_t(pf.pd, 0.2, 5)
    mc = mc_default_counts(pf.pd, 0.2, 200_000, seed=4, nu=5)
    assert np.abs(exact[-1] - mc[-1]).max() < 3e-3


def test_tranches_sum_to_index(mkt):
    yc, _, _, pf = mkt
    dist = default_count_distribution(pf.pd, 0.3)
    dets = [0, 0.03, 0.07, 0.15, 1.0]
    prot = sum((d - a) * tranche_value(pf, yc, a, d, None, dist).protection for a, d in zip(dets[:-1], dets[1:]))
    rpv = sum((d - a) * tranche_value(pf, yc, a, d, None, dist).rpv01 for a, d in zip(dets[:-1], dets[1:]))
    whole = tranche_value(pf, yc, 0, 1.0, None, dist)
    assert prot == pytest.approx(whole.protection, abs=1e-14)
    assert rpv == pytest.approx(whole.rpv01, abs=1e-12)
    # and the 0-100% tranche is correlation-independent
    assert tranche_value(pf, yc, 0, 1.0, 0.8).protection == pytest.approx(whole.protection, abs=1e-12)


def test_large_pool_limit():
    pd, rho = 0.05, 0.25
    lhp = lhp_expected_tranche_loss(pd, rho, 0.03, 0.07, 0.4)
    errs = []
    for n in (125, 500, 2000):
        dist = default_count_distribution(np.full((1, n), pd), rho)
        L = np.arange(n + 1) * 0.6 / n
        errs.append(abs(dist[0] @ np.clip(L - 0.03, 0, 0.04) - lhp))
    assert errs[0] > errs[1] > errs[2] and errs[2] < 1e-5


def test_base_correlation_round_trip_and_skew(mkt):
    yc, _, _, pf = mkt
    market = default_count_distribution_mixture(pf.pd, (0.9, 0.1), (0.15, 0.85))
    dets = [0.03, 0.07, 0.15]
    ups, a = [], 0.0
    for d in dets:
        ups.append(tranche_value(pf, yc, a, d, None, market).upfront(0.01))
        a = d
    rhos = base_correlations(pf, yc, dets, [0.01] * 3, ups)
    assert rhos[0] < rhos[1] < rhos[2]                 # the familiar upward skew
    a = 0.0
    for d, u in zip(dets, ups):
        assert price_with_base_correlation(pf, yc, a, d, 0.01, dets, rhos) == pytest.approx(u, abs=1e-9)
        a = d
    # a single (compound) correlation reprices the senior mezz but differs from base
    cc = compound_correlation(pf, yc, 0.07, 0.15, 0.01, ups[2])
    assert abs(cc - rhos[2]) > 0.01
