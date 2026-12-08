"""Discount and credit curves in the form the ISDA standard model uses.

* ``DiscountCurve``: log-linear discount factors in ACT/365F time
  (piecewise-flat instantaneous forwards), bootstrapped from deposits and
  par swaps the same way as the ISDA standard curve.
* ``HazardCurve``: piecewise-flat hazard rates (survival is log-linear in
  time), the ISDA credit-curve representation.

Both expose ``nodes`` (the dates where the forward or hazard changes), which
the exact ISDA integrals need.
"""
from __future__ import annotations

from bisect import bisect_right
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date

import numpy as np
from scipy.optimize import brentq

from . import dates as D


class _LogLinear:
    """Shared machinery: value(t) = exp(-integral of a piecewise-flat rate)."""

    def __init__(self, ref: date, node_dates: list[date], log_values: list[float]):
        self.ref = ref
        self.node_dates = list(node_dates)
        self.t = np.array([0.0] + [D.yearfrac_act365(ref, d) for d in node_dates])
        self.lv = np.array([0.0] + list(log_values))  # log of value at each node

    def time(self, d: date) -> float:
        return D.yearfrac_act365(self.ref, d)

    def _log_at(self, t: float) -> float:
        tt, lv = self.t, self.lv
        if len(tt) == 1:
            return 0.0
        if t <= tt[1]:  # flat first segment, extended back to (and before) the reference date
            return lv[1] * t / tt[1]
        if t >= tt[-1]:  # flat extrapolation of the last segment's rate
            slope = (lv[-1] - lv[-2]) / (tt[-1] - tt[-2])
            return lv[-1] + slope * (t - tt[-1])
        i = bisect_right(tt, t) - 1
        w = (t - tt[i]) / (tt[i + 1] - tt[i])
        return lv[i] + w * (lv[i + 1] - lv[i])

    def value_t(self, t: float) -> float:
        return float(np.exp(self._log_at(t)))

    def value(self, d: date) -> float:
        return self.value_t(self.time(d))

    @property
    def nodes(self) -> list[date]:
        return self.node_dates


class DiscountCurve(_LogLinear):
    def df(self, d: date) -> float:
        return self.value(d)

    def rolled(self, new_ref: date) -> DiscountCurve:
        """Forward curve seen from ``new_ref``: DF'(t) = DF(t) / DF(new_ref)."""
        base = self._log_at(self.time(new_ref))
        keep = [(d, lv) for d, lv in zip(self.node_dates, self.lv[1:]) if d > new_ref]
        if not keep:
            fwd = -(self.lv[-1] - self.lv[-2]) / (self.t[-1] - self.t[-2])
            return DiscountCurve.flat(new_ref, fwd)
        return DiscountCurve(new_ref, [d for d, _ in keep], [lv - base for _, lv in keep])

    def zero_rate(self, d: date) -> float:
        t = self.time(d)
        return -np.log(self.df(d)) / t

    @classmethod
    def flat(cls, ref: date, rate: float, horizon_years: int = 60) -> DiscountCurve:
        end = D.add_months(ref, 12 * horizon_years)
        return cls(ref, [end], [-rate * D.yearfrac_act365(ref, end)])


class HazardCurve(_LogLinear):
    """Piecewise-flat hazard rates; ``hazards[i]`` applies up to ``node_dates[i]``."""

    def survival(self, d: date) -> float:
        return self.value(d)

    def survival_t(self, t: float) -> float:
        return self.value_t(t)

    @classmethod
    def from_hazards(cls, ref: date, node_dates: list[date], hazards: list[float]) -> HazardCurve:
        lv, prev_t, acc = [], 0.0, 0.0
        for d, h in zip(node_dates, hazards):
            t = D.yearfrac_act365(ref, d)
            acc -= h * (t - prev_t)
            lv.append(acc)
            prev_t = t
        return cls(ref, node_dates, lv)

    @classmethod
    def flat(cls, ref: date, hazard: float, horizon_years: int = 60) -> HazardCurve:
        end = D.add_months(ref, 12 * horizon_years)
        return cls.from_hazards(ref, [end], [hazard])

    def hazards(self) -> np.ndarray:
        return -np.diff(self.lv) / np.diff(self.t)

    def rolled(self, new_ref: date) -> HazardCurve:
        """Conditional survival curve seen from ``new_ref``: Q'(t) = Q(t) / Q(new_ref)."""
        base = self._log_at(self.time(new_ref))
        keep = [(d, lv) for d, lv in zip(self.node_dates, self.lv[1:]) if d > new_ref]
        if not keep:
            h = self.hazards()[-1]
            return HazardCurve.flat(new_ref, h)
        return HazardCurve(new_ref, [d for d, _ in keep], [lv - base for _, lv in keep])

    def scaled(self, breaks: list[date], alphas: list[float]) -> HazardCurve:
        """Multiply hazards by alphas[k] on (breaks[k-1], breaks[k]]; the last alpha extends beyond."""
        nodes = sorted(set(self.node_dates) | {b for b in breaks if b > self.ref})
        hz = []
        prev_t = 0.0
        for d in nodes:
            t = self.time(d)
            h = -(self._log_at(t) - self._log_at(prev_t)) / (t - prev_t)
            k = next((i for i, b in enumerate(breaks) if d <= b), len(alphas) - 1)
            hz.append(h * alphas[min(k, len(alphas) - 1)])
            prev_t = t
        return HazardCurve.from_hazards(self.ref, nodes, hz)

    def bumped(self, bump: float) -> HazardCurve:
        return HazardCurve.from_hazards(self.ref, self.node_dates, list(self.hazards() + bump))


# --------------------------------------------------------------------------
# ISDA-style yield curve bootstrap
# --------------------------------------------------------------------------

@dataclass
class Deposit:
    months: int
    rate: float


@dataclass
class Swap:
    years: int
    rate: float
    fixed_freq_months: int = 6        # USD legacy ISDA curve: semi-annual 30/360
    daycount: str = "30360"


@dataclass
class CurveInstruments:
    trade_date: date
    deposits: list[Deposit] = field(default_factory=list)
    swaps: list[Swap] = field(default_factory=list)
    spot_lag: int = 2


def bootstrap_discount_curve(ci: CurveInstruments) -> DiscountCurve:
    """Bootstrap log-linear discount factors so every instrument reprices exactly.

    Deposits: DF(spot) / DF(end) = 1 + r * tau (ACT/360).
    Swaps: the floating leg is worth par, so the fixed leg must equal
    DF(spot) - DF(end), with the fixed schedule generated backward from the
    end date, Modified Following.
    """
    today = ci.trade_date
    spot = D.add_business_days(today, ci.spot_lag)
    inst: list[tuple[date, str, Deposit | Swap]] = []
    for dep in ci.deposits:
        end = D.modified_following(D.add_months(spot, dep.months))
        inst.append((end, "dep", dep))
    for sw in ci.swaps:
        end = D.modified_following(D.add_months(spot, 12 * sw.years))
        inst.append((end, "swap", sw))
    inst.sort(key=lambda x: x[0])

    node_dates: list[date] = []
    log_values: list[float] = []

    def make(trial_log: float, end: date) -> DiscountCurve:
        return DiscountCurve(today, node_dates + [end], log_values + [trial_log])

    for end, _kind, q in inst:
        err: Callable[[float], float]
        if isinstance(q, Deposit):
            tau = D.yearfrac_act360(spot, end)

            def err_dep(x, end=end, tau=tau, q=q):
                c = make(x, end)
                return c.df(spot) / c.df(end) - (1 + q.rate * tau)
            err = err_dep
        else:
            # backward-generated fixed schedule
            pay_unadj = [D.add_months(spot, 12 * q.years - k * q.fixed_freq_months)
                         for k in range(0, 12 * q.years // q.fixed_freq_months + 1)]
            pay_unadj = sorted(pay_unadj)
            adj = [D.modified_following(x) for x in pay_unadj]
            adj[0] = spot
            yf = D.yearfrac_30360 if q.daycount == "30360" else D.yearfrac_act360

            def err_swap(x, end=end, adj=adj, yf=yf, q=q):
                c = make(x, end)
                annuity = sum(yf(adj[k - 1], adj[k]) * c.df(adj[k]) for k in range(1, len(adj)))
                return q.rate * annuity - (c.df(spot) - c.df(end))
            err = err_swap
        t_end = D.yearfrac_act365(today, end)
        x = brentq(err, -t_end * 1.0 - 1.0, t_end * 1.0 + 1.0, xtol=1e-15, rtol=1e-15, maxiter=500)
        node_dates.append(end)
        log_values.append(x)
    return DiscountCurve(today, node_dates, log_values)
