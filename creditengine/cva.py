"""Counterparty risk on a CDS: CVA with wrong-way risk.

Setting: we BUY protection on a reference entity R from a dealer C that can
itself default. If C defaults first while the contract is in our favour, we
lose (1 - R_C) times its replacement value. The danger is wrong-way risk:
when C and R are correlated (a bank selling protection on another bank),
C's default tends to come exactly when R's spread has blown out, which is
when the contract is worth most.

Default times are linked by a Gaussian copula with correlation rho, as in
the standard treatment (Hull and White 2001; Brigo and Chourdakis 2009).
Conditional on C defaulting at t, R's default distribution is

    P(tau_R <= s | tau_C = t) = Phi( (Phi^-1(F_R(s)) - rho Phi^-1(F_C(t))) / sqrt(1 - rho^2) ),

so R's whole forward curve is re-marked at C's default. The CDS is then
revalued on that conditional curve. ``cva_semi_analytic`` integrates this over
t; ``cva_monte_carlo`` simulates the copula directly as an independent check.
Legs are valued with continuous premium on a fine grid (CVA is a
small adjustment, and the grid error is far below the Monte Carlo noise).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm


@dataclass
class CVAResult:
    cva: float                 # PV, per unit notional
    cva_running_bp: float      # CVA as a running spread (bp) over the risk-free annuity
    risk_free_par: float       # par spread of the CDS with no counterparty risk
    std_err: float = 0.0       # Monte Carlo only


def _flat_survival(h: float):
    return lambda t: np.exp(-h * np.asarray(t, dtype=float))


def _legs_from(t0: float, T: float, surv, r: float, R: float, n: int = 400):
    """Protection PV and premium annuity from t0 to T, both valued at t0, for a
    survival function surv(s) already conditioned on survival to t0."""
    if T - t0 <= 1e-10:
        return 0.0, 0.0
    s = np.linspace(t0, T, n + 1)
    Q = surv(s)
    disc = np.exp(-r * (s - t0))
    mid = 0.5 * (disc[1:] + disc[:-1])
    prot = (1 - R) * np.sum(mid * -np.diff(Q))
    ann = np.trapezoid(disc * Q, s)
    return float(prot), float(ann)


def _conditional_mtm(t: float, T: float, coupon: float, r: float, R_ref: float,
                     F_R, u_C: float, rho: float) -> tuple[float, float]:
    """MTM to the protection buyer at t, given C defaults at t (copula variable
    u_C = Phi^-1(F_C(t))), and P(R alive at t | C defaults at t)."""
    sq = np.sqrt(1 - rho * rho)

    def G(s):
        F = np.clip(F_R(s), 1e-300, 1 - 1e-16)
        return norm.cdf((norm.ppf(F) - rho * u_C) / sq)

    alive = 1.0 - float(G(t))
    if alive <= 1e-14:
        return 0.0, 0.0
    surv = lambda s: (1.0 - G(s)) / alive  # noqa: E731
    prot, ann = _legs_from(t, T, surv, r, R_ref)
    return prot - coupon * ann, alive


def risk_free_par(T: float, h_ref: float, r: float, R_ref: float) -> float:
    prot, ann = _legs_from(0.0, T, _flat_survival(h_ref), r, R_ref, 4000)
    return prot / ann


def cva_semi_analytic(T: float, h_ref: float, h_cpty: float, rho: float, r: float = 0.04,
                      R_ref: float = 0.4, R_cpty: float = 0.4, coupon: float | None = None,
                      n_t: int = 240) -> CVAResult:
    """CVA for buying protection to T on R from C, flat hazards, Gaussian copula.

    ``coupon`` defaults to the risk-free par spread (a new trade).
    """
    if not -1 < rho < 1:
        raise ValueError("rho must be in (-1, 1)")
    par = risk_free_par(T, h_ref, r, R_ref)
    c = par if coupon is None else coupon
    F_R = lambda s: 1 - np.exp(-h_ref * np.asarray(s, dtype=float))  # noqa: E731
    t = (np.arange(n_t) + 0.5) * T / n_t                               # midpoints
    dt = T / n_t
    total = 0.0
    for ti in t:
        FC = 1 - np.exp(-h_cpty * ti)
        u_C = norm.ppf(FC)
        mtm, alive = _conditional_mtm(ti, T, c, r, R_ref, F_R, u_C, rho)
        dens = h_cpty * np.exp(-h_cpty * ti)          # density of tau_C
        total += np.exp(-r * ti) * alive * max(mtm, 0.0) * dens * dt
    cva = (1 - R_cpty) * total
    ann_rf = _legs_from(0.0, T, _flat_survival(h_ref), r, R_ref, 4000)[1]
    return CVAResult(cva, cva / ann_rf * 1e4, par)


def cva_monte_carlo(T: float, h_ref: float, h_cpty: float, rho: float, r: float = 0.04,
                    R_ref: float = 0.4, R_cpty: float = 0.4, coupon: float | None = None,
                    n_paths: int = 200_000, seed: int = 11) -> CVAResult:
    """Direct simulation of the copula: draw correlated default times; where C
    defaults first and before T, revalue the CDS on R's conditional curve."""
    rng = np.random.default_rng(seed)
    par = risk_free_par(T, h_ref, r, R_ref)
    c = par if coupon is None else coupon
    z1 = rng.standard_normal(n_paths)
    z2 = rho * z1 + np.sqrt(1 - rho * rho) * rng.standard_normal(n_paths)
    tau_C = -np.log(1 - norm.cdf(z1)) / h_cpty
    tau_R = -np.log(1 - norm.cdf(z2)) / h_ref
    hit = (tau_C < T) & (tau_C < tau_R)
    F_R = lambda s: 1 - np.exp(-h_ref * np.asarray(s, dtype=float))  # noqa: E731
    loss = np.zeros(n_paths)
    for i in np.flatnonzero(hit):
        mtm, _ = _conditional_mtm(tau_C[i], T, c, r, R_ref, F_R, z1[i], rho)
        loss[i] = np.exp(-r * tau_C[i]) * max(mtm, 0.0)
    loss *= (1 - R_cpty)
    ann_rf = _legs_from(0.0, T, _flat_survival(h_ref), r, R_ref, 4000)[1]
    cva, se = float(loss.mean()), float(loss.std(ddof=1) / np.sqrt(n_paths))
    return CVAResult(cva, cva / ann_rf * 1e4, par, se)
