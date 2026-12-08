"""Structural (equity-implied) credit models.

Two models that turn an equity price and an equity volatility into default
probabilities and credit spreads:

* ``Merton``: the 1974 model. Equity is a European call on the firm's assets
  struck at the face value of debt. Given equity value and equity volatility,
  the asset value and asset volatility are solved jointly, which gives a
  risk-neutral default probability and a credit spread.
* ``CreditGrades``: the 2002 industry model (Finger, Finkelstein, Lardy, Pan,
  Ta and Tierney, RiskMetrics). Default happens the first time assets hit an
  uncertain default barrier L*D, where the recovery fraction L is lognormal.
  The uncertainty in L gives positive short-dated spreads, which Merton lacks.
  Survival and the par spread are in closed form.

``hazard_curve_from_survival`` turns either model's survival curve into an
ISDA piecewise-flat ``HazardCurve``, so equity-implied credit can be priced
through the same ISDA engine as market CDS quotes, which is what a
capital-structure desk compares.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date

import numpy as np
from scipy.optimize import fsolve
from scipy.stats import norm

from . import dates as D
from .curves import HazardCurve

# ---------------------------------------------------------------- Merton ----

@dataclass
class MertonFit:
    asset_value: float
    asset_vol: float
    d1: float
    d2: float
    default_prob: float     # risk-neutral P(V_T < D)
    spread: float           # continuously compounded yield spread on the debt
    equity_check: float     # model equity value at the fitted assets (should equal input)


def merton_equity(V: float, sigma_v: float, debt: float, T: float, r: float) -> tuple[float, float, float]:
    """Equity value as a call on assets. Returns (E, d1, d2)."""
    sq = sigma_v * np.sqrt(T)
    d1 = (np.log(V / debt) + (r + 0.5 * sigma_v ** 2) * T) / sq
    d2 = d1 - sq
    E = V * norm.cdf(d1) - debt * np.exp(-r * T) * norm.cdf(d2)
    return float(E), float(d1), float(d2)


def merton_fit(equity: float, equity_vol: float, debt: float, T: float, r: float) -> MertonFit:
    """Solve the two Merton equations for asset value and asset volatility.

    E = V N(d1) - D e^{-rT} N(d2)  and  sigma_E E = N(d1) sigma_V V.
    """
    if equity <= 0 or equity_vol <= 0 or debt <= 0 or T <= 0:
        raise ValueError("equity, equity_vol, debt and T must be positive")

    def eqs(x):
        V, sv = np.exp(x[0]), np.exp(x[1])
        E, d1, _ = merton_equity(V, sv, debt, T, r)
        return [E / equity - 1.0, norm.cdf(d1) * sv * V / (equity_vol * equity) - 1.0]

    V0 = equity + debt * np.exp(-r * T)
    x0 = [np.log(V0), np.log(equity_vol * equity / V0)]
    sol, info, ok, msg = fsolve(eqs, x0, full_output=True, xtol=1e-13)
    if ok != 1 or max(abs(v) for v in info["fvec"]) > 1e-9:
        raise RuntimeError(f"Merton calibration failed: {msg}")
    V, sv = float(np.exp(sol[0])), float(np.exp(sol[1]))
    E, d1, d2 = merton_equity(V, sv, debt, T, r)
    # debt value = V - E; yield spread = -ln(B / (D e^{-rT})) / T
    B = V - E
    spread = -np.log(B / (debt * np.exp(-r * T))) / T
    return MertonFit(V, sv, d1, d2, float(norm.cdf(-d2)), float(spread), E)


def merton_survival(fit: MertonFit, debt: float, r: float, t: float) -> float:
    """Risk-neutral probability that assets are above the debt face value at t."""
    if t <= 0:
        return 1.0
    sq = fit.asset_vol * np.sqrt(t)
    d2 = (np.log(fit.asset_value / debt) + (r - 0.5 * fit.asset_vol ** 2) * t) / sq
    return float(norm.cdf(d2))


# ---------------------------------------------------------- CreditGrades ----

@dataclass
class CreditGrades:
    """CreditGrades model of one issuer.

    S          share price
    sigma_s    equity volatility (annual, e.g. 0.35)
    D          debt per share
    L_bar      mean global recovery on debt (default 0.5, the published value)
    lam        st. dev. of log recovery (default 0.3, the published value)
    """
    S: float
    sigma_s: float
    D: float
    L_bar: float = 0.5
    lam: float = 0.3

    def __post_init__(self):
        if min(self.S, self.sigma_s, self.D, self.L_bar, self.lam) <= 0:
            raise ValueError("all CreditGrades inputs must be positive")
        LD = self.L_bar * self.D
        self.sigma = self.sigma_s * self.S / (self.S + LD)          # asset vol
        self.d = (self.S + LD) / LD * np.exp(self.lam ** 2)

    @property
    def leverage(self) -> float:
        """L*D / (S + L*D), the market-implied leverage in the model."""
        LD = self.L_bar * self.D
        return LD / (self.S + LD)

    def survival(self, t) -> np.ndarray:
        """P(no default by t). Closed form; note P(0) < 1 because the barrier is uncertain."""
        t = np.asarray(t, dtype=float)
        A = np.sqrt(self.sigma ** 2 * t + self.lam ** 2)
        ld = np.log(self.d)
        return norm.cdf(-A / 2 + ld / A) - self.d * norm.cdf(-A / 2 - ld / A)

    def _G(self, u: float, r: float) -> float:
        s, d = self.sigma, self.d
        z = np.sqrt(0.25 + 2 * r / s ** 2)
        su = s * np.sqrt(u)
        ld = np.log(d)
        return (d ** (z + 0.5) * norm.cdf(-ld / su - z * su)
                + d ** (-z + 0.5) * norm.cdf(-ld / su + z * su))

    def spread(self, T: float, r: float, R: float = 0.4) -> float:
        """Closed-form par CDS spread to T (continuous premium, flat rate r).

        This is the published CreditGrades formula; R is the CDS recovery
        rate, which need not equal L_bar.
        """
        if T <= 0:
            raise ValueError("T must be positive")
        r = max(r, 1e-8)   # the formula divides by r through xi*r; r -> 0 is the limit
        xi = self.lam ** 2 / self.sigma ** 2
        H = np.exp(r * xi) * (self._G(T + xi, r) - self._G(xi, r))
        P0 = float(self.survival(0.0))
        PT = float(self.survival(T))
        return float(r * (1 - R) * (1 - P0 + H) / (P0 - PT * np.exp(-r * T) - H))

    def spread_numeric(self, T: float, r: float, R: float = 0.4, n: int = 20000) -> float:
        """Same par spread by direct numerical integration of the survival curve.

        Protection = (1-R) [ (1-P(0)) + int_0^T e^{-rt} (-dP) ],
        premium annuity = int_0^T e^{-rt} P(t) dt. Used to check ``spread``.
        """
        t = np.linspace(0.0, T, n + 1)
        P = self.survival(t)
        disc = np.exp(-r * t)
        dP = -np.diff(P)
        tm = 0.5 * (t[1:] + t[:-1])
        prot = (1 - R) * ((1 - P[0]) + np.sum(np.exp(-r * tm) * dP))
        ann = np.trapezoid(disc * P, t)
        return float(prot / ann)

    @classmethod
    def implied_debt(cls, S: float, sigma_s: float, market_spread: float, T: float, r: float,
                     R: float = 0.4, L_bar: float = 0.5, lam: float = 0.3) -> float:
        """Debt per share that makes the model spread equal a market spread."""
        from scipy.optimize import brentq

        def err(logD):
            return cls(S, sigma_s, float(np.exp(logD)), L_bar, lam).spread(T, r, R) - market_spread

        lo, hi = np.log(S * 1e-3), np.log(S * 200.0)
        if err(lo) > 0 or err(hi) < 0:
            raise ValueError("market spread outside the model's reachable range")
        return float(np.exp(brentq(err, lo, hi, xtol=1e-12)))


# ---------------------------------------------- bridge to the ISDA engine ----

def hazard_curve_from_survival(ref: date, node_dates: Sequence[date], survival_fn) -> HazardCurve:
    """Piecewise-flat ISDA hazard curve matching a model's survival at the nodes.

    ``survival_fn(t)`` takes ACT/365F years. Survival is renormalised by its
    value at t=0 (CreditGrades has P(0) < 1, an instantaneous default
    probability that an ISDA curve cannot carry; it is reported separately
    as ``jump_at_zero`` by callers that need it).
    """
    nodes = sorted(node_dates)
    q0 = float(survival_fn(0.0))
    hz, t_prev, lq_prev = [], 0.0, 0.0
    for d in nodes:
        t = D.yearfrac_act365(ref, d)
        q = float(survival_fn(t)) / q0
        lq = np.log(max(q, 1e-300))
        hz.append(max((lq_prev - lq) / (t - t_prev), 0.0))
        t_prev, lq_prev = t, lq
    return HazardCurve.from_hazards(ref, nodes, hz)
