"""Synthetic but realistic market snapshots.

There is no free source of single-name CDS curves or CDX constituents, so the
examples run on a seeded synthetic CDX-IG-style portfolio: 125 names, 5y
spreads log-normally dispersed around a ~55bp index, upward-sloping curves
whose slope flattens (and can invert) for the widest names, as in real IG
curves. Every function in the engine takes real quotes in the same format.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np

from . import dates as D
from .cds import bootstrap_hazard_curve
from .curves import DiscountCurve, HazardCurve, CurveInstruments, Deposit, Swap, bootstrap_discount_curve

TENORS = (1, 2, 3, 5, 7, 10)


@dataclass
class Name:
    ticker: str
    spreads: dict          # tenor (years) -> par spread
    recovery: float
    curve: HazardCurve
    weight: float


def usd_curve(trade_date: date) -> DiscountCurve:
    """Illustrative USD curve (deposits + semi-annual swaps), roughly a 3.6-4.1% curve."""
    ci = CurveInstruments(
        trade_date,
        [Deposit(m, r) for m, r in zip([1, 3, 6, 12], [0.0375, 0.0372, 0.0368, 0.0360])],
        [Swap(y, r) for y, r in zip([2, 3, 4, 5, 7, 10, 15, 20, 30],
                                    [0.0352, 0.0350, 0.0353, 0.0358, 0.0369, 0.0384, 0.0400, 0.0405, 0.0400])])
    return bootstrap_discount_curve(ci)


def synthetic_ig_portfolio(trade_date: date, yc: DiscountCurve, n: int = 125, median_5y: float = 0.0048,
                           dispersion: float = 0.55, seed: int = 7) -> list[Name]:
    rng = np.random.default_rng(seed)
    s5 = median_5y * np.exp(rng.normal(0, dispersion, n))
    mats = [D.standard_maturity(trade_date, t) for t in TENORS]
    names = []
    for i, s in enumerate(np.sort(s5)):
        # IG curve shape: 1y ~ 25-45% of 5y, 10y ~ 130-160% of 5y; flatter for wide names
        wide = np.clip((s - 0.004) / 0.02, 0, 1)
        front = rng.uniform(0.25, 0.45) * (1 - wide) + 0.8 * wide
        back = rng.uniform(1.30, 1.60) * (1 - wide) + 1.05 * wide
        ratios = np.interp(TENORS, [1, 5, 10], [front, 1.0, back])
        sp = s * ratios
        hc = bootstrap_hazard_curve(trade_date, mats, list(sp), yc, 0.4)
        names.append(Name(f"N{i + 1:03d}", dict(zip(TENORS, sp)), 0.4, hc, 1.0 / n))
    return names
