"""CDS index analytics: intrinsic value, basis, skew adjustment and index options.

An index (CDX, iTraxx) is a portfolio of equally weighted single-name CDS
traded as one contract at a fixed coupon. It is quoted as a single flat
spread (IG) or price (HY), converted to upfront with a flat hazard curve at
the index recovery. The constituents' own curves give the *intrinsic*
value; the difference is the index basis.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from typing import Sequence

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
from scipy.stats import norm

from .cds import CDS, flat_hazard_from_spread, quoted_spread_to_upfront, value
from .curves import DiscountCurve, HazardCurve


def intrinsic_upfront(names, trade_date: date, maturity: date, coupon: float, yc: DiscountCurve,
                      curves: Sequence[HazardCurve] | None = None) -> float:
    """Weighted sum of constituent clean upfronts at the index coupon."""
    curves = curves or [n.curve for n in names]
    return float(sum(n.weight * value(CDS(trade_date, maturity, coupon, n.recovery), yc, hc).upfront(coupon)
                     for n, hc in zip(names, curves)))


def intrinsic_spread(names, trade_date, maturity, coupon, yc, index_recovery=0.4) -> float:
    """Flat quoted spread whose upfront equals the intrinsic upfront."""
    target = intrinsic_upfront(names, trade_date, maturity, coupon, yc)
    return brentq(lambda s: quoted_spread_to_upfront(trade_date, maturity, s, coupon, yc, index_recovery) - target,
                  1e-6, 2.0, xtol=1e-13)


@dataclass
class BasisReport:
    quoted_spread: float
    intrinsic_spread: float
    quoted_upfront: float
    intrinsic_upfront: float

    @property
    def basis_bp(self) -> float:
        """Index minus intrinsic, in bp of spread (positive: index trades wide)."""
        return (self.quoted_spread - self.intrinsic_spread) * 1e4


def basis(names, trade_date, maturity, coupon, yc, quoted_spread, index_recovery=0.4) -> BasisReport:
    iu = intrinsic_upfront(names, trade_date, maturity, coupon, yc)
    qu = quoted_spread_to_upfront(trade_date, maturity, quoted_spread, coupon, yc, index_recovery)
    isp = intrinsic_spread(names, trade_date, maturity, coupon, yc, index_recovery)
    return BasisReport(quoted_spread, isp, qu, iu)


def skew_adjust(names, trade_date: date, maturities: Sequence[date], quoted_spreads: Sequence[float],
                coupon: float, yc: DiscountCurve, index_recovery: float = 0.4) -> tuple[list[HazardCurve], list[float]]:
    """Adjust every constituent curve so intrinsic value matches each index maturity.

    The standard desk approach: one multiplicative hazard factor per index
    maturity bucket, applied to all names, solved sequentially. Relative
    credit quality across names is preserved; the adjusted curves are then
    consistent with the index for pricing tranches and options.
    """
    alphas: list[float] = []
    for k, (m, qs) in enumerate(zip(maturities, quoted_spreads)):
        target = quoted_spread_to_upfront(trade_date, m, qs, coupon, yc, index_recovery)
        breaks = list(maturities[:k + 1])

        def err(a, breaks=breaks, m=m, target=target):
            cv = [n.curve.scaled(breaks, alphas + [a]) for n in names]
            return intrinsic_upfront(names, trade_date, m, coupon, yc, cv) - target

        alphas.append(brentq(err, 0.2, 5.0, xtol=1e-12))
    return [n.curve.scaled(list(maturities), alphas) for n in names], alphas


# --------------------------------------------------------------------------
# Index options (payer / receiver swaptions on the index)
# --------------------------------------------------------------------------

@dataclass
class IndexOption:
    trade_date: date
    expiry: date
    maturity: date
    strike: float          # strike spread
    coupon: float
    recovery: float = 0.4

    def _fwd_upfront_fn(self, yc_fwd: DiscountCurve, smin=1e-5, smax=0.5, n=160):
        """Upfront at expiry as a function of the flat index spread at expiry (spline in log s)."""
        grid = np.exp(np.linspace(np.log(smin), np.log(smax), n))
        ups = [quoted_spread_to_upfront(self.expiry, self.maturity, s, self.coupon, yc_fwd, self.recovery)
               for s in grid]
        spl = CubicSpline(np.log(grid), ups)
        return lambda s: spl(np.log(np.clip(s, smin, smax)))


@dataclass
class OptionValue:
    payer: float
    receiver: float
    forward_adj: float     # loss-adjusted forward index value (upfront, expiry money)
    strike_value: float    # G(K): upfront of the index at expiry if spread = strike
    fep: float             # front-end protection, expiry money
    forward_spread: float  # spread centre m solved in the Pedersen calibration


def pedersen_pricer(opt: IndexOption, yc: DiscountCurve, index_spread: float, n_quad: int = 96,
                    strike_upfront: float | None = None):
    """Set up everything in the Pedersen model that does not depend on volatility
    and return ``price(vol) -> OptionValue``.

    The expensive step (the expiry upfront as a function of the index spread)
    is built once, so implied-volatility solves cost a few quadratures each.
    ``strike_upfront`` lets the strike be given as an upfront at expiry (HY
    options are struck in price: upfront = (100 - K) / 100) instead of a spread.
    """
    td = opt.trade_date
    h = flat_hazard_from_spread(td, opt.maturity, index_spread, yc, opt.recovery)
    hc = HazardCurve.flat(td, h)
    q_te = hc.survival(opt.expiry)
    df_te = yc.df(opt.expiry)
    yc_f = yc.rolled(opt.expiry)
    # forward value of the index at expiry for survivors (flat-hazard index curve)
    fwd_cds = CDS(opt.expiry, opt.maturity, opt.coupon, opt.recovery)
    u_surv = value(fwd_cds, yc_f, HazardCurve.flat(opt.expiry, h)).upfront(opt.coupon)
    fep = (1 - opt.recovery) * (1 - q_te)
    f_adj = q_te * u_surv + fep
    U = opt._fwd_upfront_fn(yc_f)
    g_k = float(U(opt.strike)) if strike_upfront is None else float(strike_upfront)
    T = (opt.expiry - td).days / 365.0
    z, w = np.polynomial.hermite_e.hermegauss(n_quad)
    w = w / w.sum()

    def price(vol: float) -> OptionValue:
        sd = vol * np.sqrt(T)

        def exp_u(m):
            return float(np.sum(w * U(m * np.exp(sd * z - 0.5 * sd * sd))))

        m = brentq(lambda m: exp_u(m) - f_adj, 1e-5, 0.5, xtol=1e-14)
        us = U(m * np.exp(sd * z - 0.5 * sd * sd))
        payer = df_te * float(np.sum(w * np.maximum(us - g_k, 0.0)))
        receiver = df_te * float(np.sum(w * np.maximum(g_k - us, 0.0)))
        return OptionValue(payer, receiver, f_adj, g_k, fep, m)

    return price


def pedersen(opt: IndexOption, yc: DiscountCurve, index_spread: float, vol: float, n_quad: int = 96) -> OptionValue:
    """Price payer/receiver index options with the Pedersen (2003) model.

    The payer exercises into long protection at the strike spread and also
    receives losses on names defaulting before expiry (front-end protection).
    At expiry the flat index spread S is log-normal with centre m; m is
    chosen so the expected exercise value E[U(S)] equals the loss-adjusted
    forward index value, which includes the front-end protection. The payoff
    compares U(S) with G(K), the strike upfront at expiry.
    """
    return pedersen_pricer(opt, yc, index_spread, n_quad)(vol)


def black_on_spread(opt: IndexOption, yc: DiscountCurve, index_spread: float, vol: float) -> tuple[float, float]:
    """Naive market shortcut: Black on the forward spread times the forward RPV01.

    Ignores front-end protection and the coupon/strike mismatch; shown only
    to quantify the error the Pedersen treatment fixes.
    """
    td = opt.trade_date
    h = flat_hazard_from_spread(td, opt.maturity, index_spread, yc, opt.recovery)
    yc_f = yc.rolled(opt.expiry)
    v = value(CDS(opt.expiry, opt.maturity, opt.coupon, opt.recovery), yc_f, HazardCurve.flat(opt.expiry, h))
    q_te = np.exp(-h * (opt.expiry - td).days / 365.0)
    rpv01 = v.risky_duration() * yc.df(opt.expiry) * q_te
    F = v.par_spread()
    T = (opt.expiry - td).days / 365.0
    d1 = (np.log(F / opt.strike) + 0.5 * vol * vol * T) / (vol * np.sqrt(T))
    d2 = d1 - vol * np.sqrt(T)
    payer = rpv01 * (F * norm.cdf(d1) - opt.strike * norm.cdf(d2))
    receiver = rpv01 * (opt.strike * norm.cdf(-d2) - F * norm.cdf(-d1))
    return payer, receiver
