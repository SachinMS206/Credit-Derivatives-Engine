"""Synthetic CDO tranches on a CDS index.

Model: one-factor Gaussian copula (Li 2000) with heterogeneous default
probabilities, equal weights and a common recovery, as for CDX IG.
Conditional on the market factor M, names default independently with

    p_i(t | M) = Phi( (Phi^-1(PD_i(t)) - sqrt(rho) M) / sqrt(1 - rho) )

and the exact distribution of the number of defaults is built with the
Andersen-Sidenius-Basu (2003) recursion, then integrated over M with
Gauss-Hermite quadrature.

Tranche [A, D] loses max(L - A, 0) capped at D - A, where L is the
portfolio loss. Recoveries amortise the top of the capital structure,
as in the CDX tranche documentation, so the tranches always add up to the
index.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm
from scipy.stats import t as student_t

from . import dates as D
from .curves import DiscountCurve, HazardCurve


@dataclass
class Portfolio:
    trade_date: date
    maturity: date
    curves: Sequence[HazardCurve]
    recovery: float = 0.4

    def __post_init__(self):
        self.n = len(self.curves)
        periods = D.cds_schedule(self.trade_date, self.maturity)
        self.pay_dates = [p.payment for p in periods]
        self.accruals = np.array([p.accrual for p in periods])
        obs = [p.accrual_end for p in periods]
        self.times = np.array([(d - self.trade_date).days / 365.0 for d in obs])
        # default probabilities, shape (n_times, n_names)
        self.pd = np.array([[1.0 - hc.survival(d) for hc in self.curves] for d in obs])


def default_count_distribution(pd: np.ndarray, rho: float, n_quad: int = 64) -> np.ndarray:
    """P(k defaults by t), shape (n_times, n+1), Gaussian copula, exact recursion."""
    z, w = np.polynomial.hermite_e.hermegauss(n_quad)
    w = w / w.sum()
    c = norm.ppf(np.clip(pd, 1e-15, 1 - 1e-15))                   # (T, n)
    sr, s1 = np.sqrt(rho), np.sqrt(1.0 - rho)
    p_cond = norm.cdf((c[:, None, :] - sr * z[None, :, None]) / s1)  # (T, Q, n)
    return _recursion(p_cond, w)


def default_count_distribution_t(pd: np.ndarray, rho: float, nu: float, n_quad: int = 48,
                                 n_chi: int = 24) -> np.ndarray:
    """Student-t copula, semi-analytic.

    X_i = (sqrt(rho) M + sqrt(1-rho) e_i) / sqrt(W / nu), W ~ chi2(nu). Given
    (M, W) names are independent, so the same recursion applies; W is
    integrated with generalised Gauss-Laguerre quadrature. Fat joint tails
    give more weight to many-default scenarios, which is what produces the
    base-correlation skew when the prices are read through a Gaussian copula.
    """
    from scipy.special import gammaln, roots_genlaguerre
    z, wz = np.polynomial.hermite_e.hermegauss(n_quad)
    wz = wz / wz.sum()
    a = nu / 2.0 - 1.0
    x, wx = roots_genlaguerre(n_chi, a)          # weight x^a e^-x; W = 2x ~ chi2(nu)
    wx = wx / np.exp(gammaln(nu / 2.0))
    wx = wx / wx.sum()
    W = 2.0 * x
    c = student_t.ppf(np.clip(pd, 1e-15, 1 - 1e-15), nu)          # (T, n)
    sr, s1 = np.sqrt(rho), np.sqrt(1.0 - rho)
    scale = np.sqrt(W / nu)                                        # (C,)
    zz = np.repeat(z, len(W)); ww = np.outer(wz, wx).ravel(); sc = np.tile(scale, len(z))
    p_cond = norm.cdf((c[:, None, :] * sc[None, :, None] - sr * zz[None, :, None]) / s1)
    return _recursion(p_cond, ww)


def default_count_distribution_mixture(pd: np.ndarray, weights: Sequence[float], rhos: Sequence[float]) -> np.ndarray:
    """Regime mixture of Gaussian copulas (calm/stressed correlation states).

    Each regime keeps every name's marginal default probability, so the
    index is still priced exactly; the stressed regime fattens the tail of
    the loss distribution, which produces the upward-sloping base-correlation
    skew seen in index tranche markets.
    """
    return np.sum([w * default_count_distribution(pd, r) for w, r in zip(weights, rhos)], axis=0)


def _recursion(p_cond: np.ndarray, w: np.ndarray) -> np.ndarray:
    T, Q, n = p_cond.shape
    dist = np.zeros((T, Q, n + 1))
    dist[:, :, 0] = 1.0
    for i in range(n):
        p = p_cond[:, :, i:i + 1]
        dist[:, :, 1:] = dist[:, :, 1:] * (1 - p) + dist[:, :, :-1] * p
        dist[:, :, 0] *= (1 - p[:, :, 0])
    return np.einsum("q,tqk->tk", w, dist)


def tranche_expected_loss(dist: np.ndarray, attach: float, detach: float, recovery: float,
                          n_total: int | None = None, realised: int = 0):
    """Expected tranche loss and outstanding notional (fractions of the original portfolio).

    ``realised`` names have already defaulted (out of ``n_total``); ``dist`` is
    the default-count distribution of the survivors. Returned losses include
    the realised part.
    """
    n = dist.shape[1] - 1
    n_total = n_total or n
    k = np.arange(n + 1) + realised
    L = k * (1 - recovery) / n_total
    R = k * recovery / n_total
    loss = np.clip(L - attach, 0, detach - attach)
    # recoveries amortise from the top: the tranche's upper bound becomes min(D, 1 - R)
    top = np.minimum(detach, 1.0 - R)
    bottom = np.maximum(attach, L)
    outstanding = np.clip(top - bottom, 0, None)
    return dist @ loss, dist @ outstanding


@dataclass
class TrancheValue:
    protection: float      # PV of protection leg (fraction of tranche notional)
    rpv01: float           # PV of 1 unit running coupon (fraction of tranche notional)

    def upfront(self, coupon: float) -> float:
        return self.protection - coupon * self.rpv01

    def par_spread(self) -> float:
        return self.protection / self.rpv01


def tranche_value(pf: Portfolio, yc: DiscountCurve, attach: float, detach: float, rho: float | None,
                  dist: np.ndarray | None = None, n_total: int | None = None, realised: int = 0) -> TrancheValue:
    """Protection and premium legs, losses paid at period ends (quarterly), coupon on average notional.

    With ``realised`` > 0 the portfolio holds the survivors only; losses
    already taken are excluded from the protection leg (they were settled)
    and the tranche notional starts reduced.
    """
    if dist is None:
        if rho is None:
            raise ValueError("give either rho or a default-count distribution")
        dist = default_count_distribution(pf.pd, rho)
    el, out = tranche_expected_loss(dist, attach, detach, pf.recovery, n_total, realised)
    width = detach - attach
    l0, o0 = tranche_expected_loss(np.eye(1, dist.shape[1]), attach, detach, pf.recovery, n_total, realised)
    el = np.r_[l0, el]
    out = np.r_[o0, out]
    df = np.array([yc.df(d) for d in pf.pay_dates])
    prot = float(np.sum(df * np.diff(el)))
    rpv01 = float(np.sum(df * pf.accruals * 0.5 * (out[1:] + out[:-1])))
    return TrancheValue(prot / width, rpv01 / width)


def compound_correlation(pf, yc, attach, detach, coupon, market_upfront, lo=1e-4, hi=0.999):
    """Flat correlation that reprices one tranche (may not exist for mezzanine)."""
    f = lambda r: tranche_value(pf, yc, attach, detach, r).upfront(coupon) - market_upfront
    return brentq(f, lo, hi, xtol=1e-10)


def base_correlations(pf, yc, detachments: Sequence[float], coupons: Sequence[float],
                      market_upfronts: Sequence[float]) -> list[float]:
    """Bootstrap the base correlation curve from tranche quotes.

    Tranche [K_{i-1}, K_i] at coupon c_i is the difference of two equity
    tranches priced at the *same* coupon: PV[0,K_i](rho_i) - PV[0,K_{i-1}](rho_{i-1}).
    Solve for rho_i given the rho_{i-1} already found.
    """
    rhos: list[float] = []
    prev_k = 0.0
    for k, c, u in zip(detachments, coupons, market_upfronts):
        if k >= 1.0:  # the 0-100% tranche is the index: no correlation dependence
            break
        prev_pv = 0.0
        if rhos:
            v = tranche_value(pf, yc, 0.0, prev_k, rhos[-1])
            prev_pv = prev_k * v.upfront(c)
        target = prev_pv + (k - prev_k) * u

        def f(r, k=k, c=c, target=target):
            return k * tranche_value(pf, yc, 0.0, k, r).upfront(c) - target
        rhos.append(brentq(f, 1e-4, 0.999, xtol=1e-10))
        prev_k = k
    return rhos


def price_with_base_correlation(pf, yc, attach, detach, coupon, detachments, rhos) -> float:
    """Price any tranche by interpolating the base correlation curve (bespoke pricing)."""
    def rho_at(k):
        return float(np.interp(k, detachments, rhos))
    pv_d = detach * tranche_value(pf, yc, 0.0, detach, rho_at(detach)).upfront(coupon)
    pv_a = attach * tranche_value(pf, yc, 0.0, attach, rho_at(attach)).upfront(coupon) if attach > 0 else 0.0
    return (pv_d - pv_a) / (detach - attach)


# --------------------------------------------------------------------------
# Large homogeneous pool (Vasicek) and Monte Carlo cross-checks
# --------------------------------------------------------------------------

def lhp_expected_tranche_loss(pd: float, rho: float, attach: float, detach: float,
                              recovery: float) -> float:
    """Vasicek large-pool limit: L(M) = (1-R) p(M), integrated over M.

    The payoff has kinks where L(M) crosses the attachment and detachment,
    so the integral is split there and done adaptively (Gauss-Hermite on a
    kinked integrand converges slowly).
    """
    from scipy.integrate import quad
    lgd = 1 - recovery
    c, sr, s1 = norm.ppf(pd), np.sqrt(rho), np.sqrt(1 - rho)

    def loss(m):
        return lgd * norm.cdf((c - sr * m) / s1)

    def kink(level):  # M where L(M) = level (L is decreasing in M)
        if level <= 0 or level >= lgd:
            return None
        return (c - s1 * norm.ppf(level / lgd)) / sr

    pts = sorted(k for k in (kink(attach), kink(detach)) if k is not None)
    f = lambda m: np.clip(loss(m) - attach, 0, detach - attach) * norm.pdf(m)
    edges = [-12.0] + pts + [12.0]
    return float(sum(quad(f, a, b, epsabs=1e-14, epsrel=1e-12, limit=200)[0] for a, b in zip(edges[:-1], edges[1:])))


def mc_default_counts(pd: np.ndarray, rho: float, n_paths: int, seed: int = 0, nu: float | None = None,
                      chunk: int = 20000) -> np.ndarray:
    """Monte Carlo default-count distribution at each time; Student-t copula if ``nu`` is given."""
    rng = np.random.default_rng(seed)
    T, n = pd.shape
    hist = np.zeros((T, n + 1))
    if nu is None:
        thresh = norm.ppf(np.clip(pd, 1e-15, 1 - 1e-15))
    else:
        thresh = student_t.ppf(np.clip(pd, 1e-15, 1 - 1e-15), nu)
    done = 0
    while done < n_paths:
        m = min(chunk, n_paths - done)
        M = rng.standard_normal((m, 1))
        X = np.sqrt(rho) * M + np.sqrt(1 - rho) * rng.standard_normal((m, n))
        if nu is not None:
            X = X / np.sqrt(rng.chisquare(nu, (m, 1)) / nu)
        for j in range(T):
            k = (X < thresh[j]).sum(axis=1)
            hist[j] += np.bincount(k, minlength=n + 1)
        done += m
    return hist / n_paths
