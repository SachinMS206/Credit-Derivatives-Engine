"""Single-name CDS options (credit swaptions).

A payer option gives the right, at expiry t_e, to buy protection on the
reference entity from t_e to T at a running strike spread K. Single-name
options knock out if the name defaults before expiry (the market standard);
a non-knockout payer also receives the front-end protection.

Pricing is Black's formula on the forward par spread under the risky-annuity
measure (Hull and White 2003; Schonbucher 2003):

    payer    = A (F N(d1) - K N(d2)),     receiver = A (K N(-d2) - F N(-d1)),
    d1,2     = (ln(F/K) +- sigma^2 t_e / 2) / (sigma sqrt(t_e)),

where A is the forward risky annuity (zero on default before expiry) and
F = forward protection / A. Both forward legs come from the ISDA engine as
the difference between the T and t_e contracts, so the option is priced
consistently with the CDS curve it is written on. (Index options are in
``index.py``: they need front-end protection and the Pedersen adjustment,
which single names do not.)
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

from . import cds as C
from . import dates as D
from .curves import DiscountCurve, HazardCurve


@dataclass
class ForwardCDS:
    protection: float   # PV today of (1-R) paid on default between t_e and T
    annuity: float      # PV today of 1/yr running premium from t_e to T, zero if default before t_e
    surv_expiry: float  # P(no default before expiry)
    df_expiry: float

    @property
    def spread(self) -> float:
        return self.protection / self.annuity


def forward_cds(trade_date: date, expiry: date, maturity: date, yc: DiscountCurve,
                hc: HazardCurve, recovery: float = 0.4) -> ForwardCDS:
    """Forward-starting CDS legs from the ISDA engine (expiry should be a CDS roll date)."""
    if not trade_date < expiry < maturity:
        raise ValueError("need trade_date < expiry < maturity")
    long = C.CDS(trade_date, maturity, 1.0, recovery)
    short = C.CDS(trade_date, expiry, 1.0, recovery)
    prot = C.protection_leg(long, yc, hc) - C.protection_leg(short, yc, hc)
    a_long = sum(C.premium_leg_rpv01(long, yc, hc))
    a_short = sum(C.premium_leg_rpv01(short, yc, hc))
    return ForwardCDS(prot, a_long - a_short, hc.survival(expiry), yc.df(expiry))


@dataclass
class OptionPrice:
    premium: float          # PV per unit notional
    forward_spread: float
    annuity: float
    d1: float
    d2: float
    vega: float             # d premium / d sigma (per 1.00 of vol)
    delta: float            # d premium / d forward spread


def black_cds_option(fwd: ForwardCDS, strike: float, vol: float, t_expiry: float,
                     payer: bool = True, knockout: bool = True,
                     recovery: float = 0.4) -> OptionPrice:
    A, F, K = fwd.annuity, fwd.spread, strike
    if vol <= 0 or t_expiry <= 0:
        intrinsic = A * max((F - K) if payer else (K - F), 0.0)
        d1 = d2 = np.inf if (F > K) == payer else -np.inf
        prem, vega, delta = intrinsic, 0.0, A * float((F > K) if payer else -(F < K))
    else:
        sq = vol * np.sqrt(t_expiry)
        d1 = (np.log(F / K) + 0.5 * sq * sq) / sq
        d2 = d1 - sq
        if payer:
            prem = A * (F * norm.cdf(d1) - K * norm.cdf(d2))
            delta = A * norm.cdf(d1)
        else:
            prem = A * (K * norm.cdf(-d2) - F * norm.cdf(-d1))
            delta = -A * norm.cdf(-d1)
        vega = A * F * norm.pdf(d1) * np.sqrt(t_expiry)
    if payer and not knockout:
        # the holder of a non-knockout payer also gets the loss if default comes first
        prem += (1 - recovery) * (1 - fwd.surv_expiry) * fwd.df_expiry
    return OptionPrice(float(prem), F, A, float(d1), float(d2), float(vega), float(delta))


def implied_vol(fwd: ForwardCDS, strike: float, premium: float, t_expiry: float,
                payer: bool = True) -> float:
    """Black vol that reproduces a knockout option premium."""
    f = lambda v: black_cds_option(fwd, strike, v, t_expiry, payer).premium - premium  # noqa: E731
    lo, hi = 1e-4, 5.0
    if f(lo) > 0 or f(hi) < 0:
        raise ValueError("premium outside the no-arbitrage range")
    return float(brentq(f, lo, hi, xtol=1e-12))


def year_fraction(trade_date: date, expiry: date) -> float:
    return D.yearfrac_act365(trade_date, expiry)
