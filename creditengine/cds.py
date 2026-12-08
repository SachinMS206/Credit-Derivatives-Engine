"""Single-name CDS under the ISDA standard model.

Everything here is written from the published ISDA / Markit methodology:

* protection leg: exact integral of (1-R) dQ discounted, with piecewise-flat
  forwards and hazards between the merged curve nodes;
* premium leg: risky coupons (survival observed the day before payment) plus
  accrual-on-default, integrated exactly per sub-period, with the ISDA
  "half-day" accrual bias and a Taylor expansion when f + h is tiny;
* trade-date conventions: step-in T+1, cash settlement T+3 business days,
  accrued paid from the accrual start to the step-in date.

All PVs are per unit notional, seen from the protection buyer.
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
from scipy.optimize import brentq

from . import dates as D
from .curves import DiscountCurve, HazardCurve

HALF_DAY = 1.0 / 730.0


@dataclass
class CDS:
    trade_date: date
    maturity: date
    coupon: float              # running coupon, e.g. 0.01 or 0.05
    recovery: float = 0.4
    notional: float = 1.0

    def __post_init__(self):
        self.periods = D.cds_schedule(self.trade_date, self.maturity)
        self.stepin = self.trade_date + timedelta(days=1)
        self.cash_settle = D.add_business_days(self.trade_date, 3)

    # -- accrued -----------------------------------------------------------
    def accrued(self) -> float:
        """Accrued premium paid to the seller at settlement (per unit, at coupon)."""
        first = self.periods[0]
        return self.coupon * (self.stepin - first.accrual_start).days / 360.0

    def accrued_days(self) -> int:
        return (self.stepin - self.periods[0].accrual_start).days


def _merged_nodes(yc: DiscountCurve, hc: HazardCurve) -> list[date]:
    return sorted(set(yc.nodes) | set(hc.nodes))


def protection_leg(cds: CDS, yc: DiscountCurve, hc: HazardCurve) -> float:
    """PV at trade date of (1-R) paid at default between step-in-1 and maturity."""
    nodes = _merged_nodes(yc, hc)
    eff = cds.stepin
    d0 = eff - timedelta(days=1)
    P0, Q0 = yc.df(d0), hc.survival(d0)
    pv = 0.0
    seg_ends = [d for d in nodes[bisect_right(nodes, eff):] if d < cds.maturity] + [cds.maturity]
    for d1 in seg_ends:
        P1, Q1 = yc.df(d1), hc.survival(d1)
        f = np.log(P0) - np.log(P1)
        h = np.log(Q0) - np.log(Q1)
        fh = f + h
        if fh < 1e-4:
            fh2 = fh * fh
            pv += P0 * Q0 * h * (1 - 0.5 * fh + fh2 / 6 - fh2 * fh / 24 + fh2 * fh2 / 120)
        else:
            pv += h / fh * (P0 * Q0 - P1 * Q1)
        P0, Q0 = P1, Q1
    return (1 - cds.recovery) * pv


def premium_leg_rpv01(cds: CDS, yc: DiscountCurve, hc: HazardCurve,
                      half_day_bias: bool = True, quantlib_compat: bool = False) -> tuple[float, float]:
    """Risky annuity (per unit coupon) split into (coupons, accrual-on-default)."""
    nodes = _merged_nodes(yc, hc)
    eff = cds.stepin
    coupons = 0.0
    aod = 0.0
    last = cds.periods[-1]
    for p in cds.periods:
        # ISDA C code (cds.c / feeleg.c): the last accrual end is maturity + 1
        # and survival is observed at accrual end - 1, i.e. on the maturity date.
        # QuantLib's IsdaCdsEngine observes at payment date - 1 instead, which
        # differs for the last period unless maturity falls on a Sunday.
        if quantlib_compat:
            obs = p.payment - timedelta(days=1)
        else:
            obs = p.accrual_end if p is last else p.accrual_end - timedelta(days=1)
        if p.payment > eff:  # coupons not yet paid at the effective protection start
            coupons += p.accrual * yc.df(p.payment) * hc.survival(obs)
        if p.accrual_end <= eff:
            continue
        start = max(p.accrual_start, eff) - timedelta(days=1)
        end = obs
        tstart = yc.time(p.accrual_start - timedelta(days=1)) - (HALF_DAY if half_day_bias else 0.0)
        local = [start] + nodes[bisect_right(nodes, start):bisect_left(nodes, end)] + [end]
        t0, P0, Q0 = yc.time(local[0]), yc.df(local[0]), hc.survival(local[0])
        acc = 0.0
        for d1 in local[1:]:
            t1, P1, Q1 = yc.time(d1), yc.df(d1), hc.survival(d1)
            f = np.log(P0) - np.log(P1)
            h = np.log(Q0) - np.log(Q1)
            fh = f + h
            if fh < 1e-4:
                fh2 = fh * fh
                acc += h * P0 * Q0 * ((t0 - tstart) * (1 - 0.5 * fh + fh2 / 6 - fh2 * fh / 24)
                                      + (t1 - t0) * (0.5 - fh / 3 + fh2 / 8 - fh2 * fh / 30))
            else:
                acc += (h / fh) * ((t1 - t0) * ((P0 * Q0 - P1 * Q1) / fh - P1 * Q1)
                                   + (t0 - tstart) * (P0 * Q0 - P1 * Q1))
            t0, P0, Q0 = t1, P1, Q1
        aod += acc * 365.0 / 360.0
    return coupons, aod


@dataclass
class CDSValuation:
    protection: float      # PV of protection leg at trade date
    rpv01: float           # risky annuity, coupons + accrual on default, at trade date
    accrual_frac: float    # accrued fraction (ACT/360) rebated at settlement
    df_settle: float       # discount factor to cash settlement (T+3)

    def dirty_pv(self, coupon: float) -> float:
        """Buyer's PV of the legs at trade date: protection - coupon * annuity."""
        return self.protection - coupon * self.rpv01

    def clean_pv(self, coupon: float) -> float:
        """Buyer's PV including the accrued rebate the seller pays at settlement."""
        return self.dirty_pv(coupon) + coupon * self.accrual_frac * self.df_settle

    def par_spread(self) -> float:
        """Running spread that makes the clean PV zero."""
        return self.protection / (self.rpv01 - self.accrual_frac * self.df_settle)

    def upfront(self, coupon: float) -> float:
        """Clean upfront (fraction of notional) paid by the buyer at cash settlement."""
        return self.clean_pv(coupon) / self.df_settle

    def cash_settlement(self, coupon: float) -> float:
        """Cash the buyer pays at T+3: clean upfront less the accrued rebate."""
        return self.upfront(coupon) - coupon * self.accrual_frac

    def risky_duration(self) -> float:
        """Clean risky annuity, valued at settlement (spread DV01 per unit spread)."""
        return (self.rpv01 - self.accrual_frac * self.df_settle) / self.df_settle


def value(cds: CDS, yc: DiscountCurve, hc: HazardCurve, half_day_bias: bool = True,
          quantlib_compat: bool = False) -> CDSValuation:
    prot = protection_leg(cds, yc, hc)
    c, a = premium_leg_rpv01(cds, yc, hc, half_day_bias, quantlib_compat)
    return CDSValuation(prot, c + a, cds.accrued_days() / 360.0, yc.df(cds.cash_settle))


# --------------------------------------------------------------------------
# Quote conversion and curve building
# --------------------------------------------------------------------------

def flat_hazard_from_spread(trade_date: date, maturity: date, spread: float,
                            yc: DiscountCurve, recovery: float = 0.4) -> float:
    """Flat hazard rate that prices a CDS paying ``spread`` at par (clean).

    This is the Markit "quoted spread" convention.
    """
    cds = CDS(trade_date, maturity, spread, recovery)

    def err(h):
        return value(cds, yc, HazardCurve.flat(trade_date, h)).clean_pv(spread)

    return brentq(err, 1e-10, 10.0, xtol=1e-14)


def quoted_spread_to_upfront(trade_date: date, maturity: date, quoted_spread: float,
                             coupon: float, yc: DiscountCurve, recovery: float = 0.4) -> float:
    h = flat_hazard_from_spread(trade_date, maturity, quoted_spread, yc, recovery)
    cds = CDS(trade_date, maturity, coupon, recovery)
    return value(cds, yc, HazardCurve.flat(trade_date, h)).upfront(coupon)


def upfront_to_quoted_spread(trade_date: date, maturity: date, upfront: float,
                             coupon: float, yc: DiscountCurve, recovery: float = 0.4) -> float:
    return brentq(lambda s: quoted_spread_to_upfront(trade_date, maturity, s, coupon, yc, recovery) - upfront,
                  1e-6, 5.0, xtol=1e-13)


def bootstrap_hazard_curve(trade_date: date, maturities: Sequence[date], spreads: Sequence[float],
                           yc: DiscountCurve, recovery: float = 0.4,
                           upfronts: Sequence[float] | None = None,
                           coupons: Sequence[float] | None = None) -> HazardCurve:
    """Piecewise-flat hazard curve repricing a term structure of CDS quotes.

    Quotes are par spreads (clean PV zero), or, if ``upfronts`` and
    ``coupons`` are given, upfronts at standard coupons.
    """
    dates_: list[date] = []
    hz: list[float] = []
    for i, m in enumerate(maturities):
        cpn = coupons[i] if coupons is not None else spreads[i]
        cds = CDS(trade_date, m, cpn, recovery)
        target = upfronts[i] if upfronts is not None else 0.0

        def err(h, m=m, cds=cds, cpn=cpn, target=target):
            hc = HazardCurve.from_hazards(trade_date, dates_ + [m], hz + [h])
            v = value(cds, yc, hc)
            return (v.upfront(cpn) if upfronts is not None else v.clean_pv(cpn)) - target

        h = brentq(err, -0.05 if hz else 1e-10, 10.0, xtol=1e-14)
        dates_.append(m)
        hz.append(h)
    return HazardCurve.from_hazards(trade_date, dates_, hz)


# --------------------------------------------------------------------------
# Risk
# --------------------------------------------------------------------------

@dataclass
class CDSRisk:
    pv: float          # buyer clean PV (per notional)
    par_spread: float
    cs01: float        # PV change for +1bp parallel bump of the quoted spread curve
    rr01: float        # PV change for +1% recovery (spreads held fixed, curve rebuilt)
    ir01: float        # PV change for +1bp parallel shift of zero rates
    jtd: float         # jump-to-default: (1-R) - pv - accrued paid (buyer view)
    theta_1d: float    # PV change from rolling one calendar day, curves unchanged


def risk(cds: CDS, yc: DiscountCurve, maturities: Sequence[date], spreads: Sequence[float]) -> CDSRisk:
    """Market-standard bucketed-free risk measures for a trade on a quoted curve."""
    td = cds.trade_date
    hc = bootstrap_hazard_curve(td, maturities, spreads, yc, cds.recovery)
    v = value(cds, yc, hc)
    pv = v.clean_pv(cds.coupon)

    hc_up = bootstrap_hazard_curve(td, maturities, [s + 1e-4 for s in spreads], yc, cds.recovery)
    cs01 = value(cds, yc, hc_up).clean_pv(cds.coupon) - pv

    rec_cds = CDS(td, cds.maturity, cds.coupon, cds.recovery + 0.01, cds.notional)
    hc_r = bootstrap_hazard_curve(td, maturities, spreads, yc, cds.recovery + 0.01)
    rr01 = value(rec_cds, yc, hc_r).clean_pv(cds.coupon) - pv

    yc_up = DiscountCurve(yc.ref, yc.nodes, list(yc.lv[1:] - 1e-4 * yc.t[1:]))
    hc_ir = bootstrap_hazard_curve(td, maturities, spreads, yc_up, cds.recovery)
    ir01 = value(cds, yc_up, hc_ir).clean_pv(cds.coupon) - pv

    jtd = (1 - cds.recovery) - pv

    nxt = td + timedelta(days=1)
    yc_n = DiscountCurve(nxt, yc.nodes, [lv - yc._log_at(yc.time(nxt)) for lv in yc.lv[1:]])
    hc_n = bootstrap_hazard_curve(nxt, maturities, spreads, yc_n, cds.recovery)
    theta = value(CDS(nxt, cds.maturity, cds.coupon, cds.recovery), yc_n, hc_n).clean_pv(cds.coupon) - pv
    return CDSRisk(pv, v.par_spread(), cs01, rr01, ir01, jtd, theta)


def bucketed_cs01(cds: CDS, yc: DiscountCurve, maturities: Sequence[date], spreads: Sequence[float],
                  bump: float = 1e-4) -> list[float]:
    """CS01 by curve tenor: bump one quoted spread at a time and rebootstrap.

    This is what a desk hedges against: each bucket says how much of the
    on-the-run CDS at that tenor offsets the trade's spread risk.
    """
    td = cds.trade_date
    base = value(cds, yc, bootstrap_hazard_curve(td, maturities, spreads, yc, cds.recovery)).clean_pv(cds.coupon)
    out = []
    for i in range(len(spreads)):
        sp = list(spreads)
        sp[i] += bump
        hc = bootstrap_hazard_curve(td, maturities, sp, yc, cds.recovery)
        out.append(value(cds, yc, hc).clean_pv(cds.coupon) - base)
    return out


def hedge_notionals(cds: CDS, yc: DiscountCurve, maturities: Sequence[date], spreads: Sequence[float]) -> list[float]:
    """Notionals of par CDS at each tenor that flatten every CS01 bucket (per unit notional)."""
    bk = np.array(bucketed_cs01(cds, yc, maturities, spreads))
    M = np.column_stack([bucketed_cs01(CDS(cds.trade_date, m, s, cds.recovery), yc, maturities, spreads)
                         for m, s in zip(maturities, spreads)])
    return list(np.linalg.solve(M, -bk))
