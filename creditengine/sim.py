"""Trading simulations with full revaluation and P&L attribution.

1. ``curve_trade_mc``: a single-name 5s10s curve trade under stochastic
   spreads and random default, run with two hedge ratios (CS01-neutral and
   jump-to-default-neutral). Every step is fully revalued with the ISDA
   pricer and the P&L is split into carry, spread delta, convexity and
   default; the parts must add up to the full revaluation.

2. ``tranche_hedge_grid``: an equity tranche delta-hedged with the index,
   revalued under joint index-spread shocks and idiosyncratic defaults,
   plus correlation and time-decay sensitivities. This is the desk risk
   report that shows what the hedge leaves behind.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np

from . import dates as D
from .cds import CDS, value
from .curves import DiscountCurve, HazardCurve
from .tranche import Portfolio, default_count_distribution_mixture, tranche_value


# --------------------------------------------------------------------------
# 1. Curve trade Monte Carlo
# --------------------------------------------------------------------------

def _tenor_curve(ref: date, tenor_hazards: list[tuple[float, float]], mult: float) -> HazardCurve:
    """Hazard curve defined by (tenor in years, hazard) buckets, scaled by mult, seen from ref."""
    nodes = [ref + timedelta(days=int(round(365 * t))) for t, _ in tenor_hazards]
    return HazardCurve.from_hazards(ref, nodes, [h * mult for _, h in tenor_hazards])


@dataclass
class CurveTradeResult:
    label: str
    n_short: float               # notional of the 5y leg (protection bought, +)
    n_long: float                # notional of the 10y leg (protection sold, -)
    pnl: np.ndarray              # total P&L per path
    carry: np.ndarray
    delta: np.ndarray
    convexity: np.ndarray
    default: np.ndarray
    defaulted: np.ndarray        # bool per path
    max_explain_error: float     # max |total - sum of parts| over all steps and paths

    def summary(self) -> dict:
        p = self.pnl
        q = np.quantile(p, 0.01)
        return {
            "hedge": self.label,
            "5y notional": self.n_short,
            "10y notional": self.n_long,
            "mean": p.mean(), "stdev": p.std(), "1% VaR": -q, "1% ES": -p[p <= q].mean(),
            "P(default)": self.defaulted.mean(),
            "mean | no default": p[~self.defaulted].mean(),
            "mean | default": p[self.defaulted].mean() if self.defaulted.any() else np.nan,
            "carry": self.carry.mean(), "delta": self.delta.mean(),
            "convexity": self.convexity.mean(), "default P&L": self.default.mean(),
        }


def curve_trade_mc(trade_date: date, yc: DiscountCurve, tenor_hazards, recovery=0.4, coupon=0.01,
                   notional_10y=10_000_000.0, hedge="cs01", horizon_weeks=52, n_paths=2000,
                   vol=0.5, kappa=0.3, seed=0) -> CurveTradeResult:
    """Sell 10y protection, buy 5y protection; weekly full revaluation for one year.

    Spread model: the whole hazard curve (in tenor space) is multiplied by
    exp(x_t), x an Ornstein-Uhlenbeck process (log-spread vol ``vol``). The
    default intensity is the 1y hazard times exp(x_t); a default settles both
    legs at (1 - R) and pays accrued.
    """
    m5, m10 = D.standard_maturity(trade_date, 5), D.standard_maturity(trade_date, 10)
    c5, c10 = CDS(trade_date, m5, coupon, recovery), CDS(trade_date, m10, coupon, recovery)

    def pv(cds, ref, mult, yc_ref):
        hc = _tenor_curve(ref, tenor_hazards, mult)
        trade = CDS(ref, cds.maturity, coupon, recovery)
        # an existing position is marked dirty: it owes the full current coupon
        return value(trade, yc_ref, hc).dirty_pv(coupon)

    # hedge ratio from d PV / d x at inception
    eps = 1e-4
    d5 = (pv(c5, trade_date, np.exp(eps), yc) - pv(c5, trade_date, np.exp(-eps), yc)) / (2 * eps)
    d10 = (pv(c10, trade_date, np.exp(eps), yc) - pv(c10, trade_date, np.exp(-eps), yc)) / (2 * eps)
    if hedge == "cs01":
        n5 = notional_10y * d10 / d5
        label = "CS01-neutral"
    elif hedge == "jtd":
        n5 = notional_10y  # same default payout on both legs
        label = "JTD-neutral"
    else:
        raise ValueError(hedge)
    n10 = notional_10y

    rng = np.random.default_rng(seed)
    dt = 7 / 365
    weeks = horizon_weeks
    h1 = tenor_hazards[0][1]
    # forward-rolled discount curves per step (shared by all paths)
    refs = [trade_date + timedelta(days=7 * k) for k in range(weeks + 1)]
    ycs = [yc.rolled(r) if k else yc for k, r in enumerate(refs)]

    tot = np.zeros(n_paths); car = np.zeros(n_paths); dlt = np.zeros(n_paths)
    cvx = np.zeros(n_paths); dfl = np.zeros(n_paths); dead = np.zeros(n_paths, bool)
    max_err = 0.0
    for i in range(n_paths):
        x = 0.0
        # book value = n5 * PV5 (buyer) - n10 * PV10 (buyer) ; both entered at fair upfront
        v_prev = n5 * pv(c5, refs[0], 1.0, ycs[0]) - n10 * pv(c10, refs[0], 1.0, ycs[0])
        for k in range(1, weeks + 1):
            r0, r1 = refs[k - 1], refs[k]
            # default during the week (intensity from the start-of-week state)
            lam = h1 * np.exp(x)
            if rng.random() < 1 - np.exp(-lam * dt):
                # both legs settle at (1-R) less premium accrued since the last coupon;
                # the positions (marked at v_prev) disappear.
                last_cpn = max([p.accrual_start for p in c5.periods if p.accrual_start <= r1])
                acc = (r1 - last_cpn).days / 360 * coupon
                payout = (n5 - n10) * ((1 - recovery) - acc)
                d_pnl = payout - v_prev
                dfl[i] += d_pnl; tot[i] += d_pnl; dead[i] = True
                break
            x_new = x * np.exp(-kappa * dt) + vol * np.sqrt((1 - np.exp(-2 * kappa * dt)) / (2 * kappa)) * rng.standard_normal()
            # coupons paid during the week: we pay on the 5y, receive on the 10y
            cpn_cash = sum(-n5 * p.accrual * coupon for p in c5.periods if r0 < p.payment <= r1)
            cpn_cash += sum(n10 * p.accrual * coupon for p in c10.periods if r0 < p.payment <= r1)
            # carry: roll a week, spreads unchanged; delta: linear in dx; convexity: remainder
            v_carry = n5 * pv(c5, r1, np.exp(x), ycs[k]) - n10 * pv(c10, r1, np.exp(x), ycs[k])
            g5 = (pv(c5, r1, np.exp(x + eps), ycs[k]) - pv(c5, r1, np.exp(x - eps), ycs[k])) / (2 * eps)
            g10 = (pv(c10, r1, np.exp(x + eps), ycs[k]) - pv(c10, r1, np.exp(x - eps), ycs[k])) / (2 * eps)
            v_new = n5 * pv(c5, r1, np.exp(x_new), ycs[k]) - n10 * pv(c10, r1, np.exp(x_new), ycs[k])
            carry = v_carry - v_prev + cpn_cash
            delta = (n5 * g5 - n10 * g10) * (x_new - x)
            conv = v_new - v_carry - delta
            total = v_new - v_prev + cpn_cash
            max_err = max(max_err, abs(total - (carry + delta + conv)))
            car[i] += carry; dlt[i] += delta; cvx[i] += conv; tot[i] += total
            v_prev, x = v_new, x_new
    return CurveTradeResult(label, n5, n10, tot, car, dlt, cvx, dfl, dead, max_err)


# --------------------------------------------------------------------------
# 2. Delta-hedged equity tranche: scenario grid
# --------------------------------------------------------------------------

@dataclass
class TrancheBook:
    trade_date: date
    maturity: date
    curves: list            # constituent hazard curves (skew-adjusted)
    yc: DiscountCurve
    attach: float = 0.0
    detach: float = 0.03
    coupon: float = 0.01
    index_coupon: float = 0.01
    regime_weights: tuple = (0.9, 0.1)
    regime_rhos: tuple = (0.15, 0.85)
    recovery: float = 0.4

    def _pf(self, mult=1.0, alive=None, ref=None):
        ref = ref or self.trade_date
        cv = self.curves if alive is None else [c for c, a in zip(self.curves, alive) if a]
        if mult != 1.0:
            cv = [HazardCurve.from_hazards(c.ref, c.nodes, list(c.hazards() * mult)) for c in cv]
        if ref != self.trade_date:
            cv = [c.rolled(ref) for c in cv]
        return Portfolio(ref, self.maturity, cv, self.recovery)

    def tranche_pv(self, mult=1.0, killed=(), rho_shift=0.0, ref=None):
        """Long-protection tranche PV per unit tranche notional, plus losses already settled."""
        n = len(self.curves)
        alive = np.ones(n, bool); alive[list(killed)] = False
        pf = self._pf(mult, alive, ref)
        yc = self.yc if ref is None else self.yc.rolled(ref)
        dist = default_count_distribution_mixture(pf.pd, self.regime_weights,
                                                  [min(r + rho_shift, 0.99) for r in self.regime_rhos])
        v = tranche_value(pf, yc, self.attach, self.detach, None, dist, n_total=n, realised=len(killed))
        settled = np.clip(len(killed) * (1 - self.recovery) / n - self.attach, 0, self.detach - self.attach)
        return v.upfront(self.coupon) + settled / (self.detach - self.attach)

    def index_pv(self, mult=1.0, killed=(), ref=None):
        """Long-protection index PV per unit index notional, plus default settlements."""
        ref = ref or self.trade_date
        yc = self.yc if ref == self.trade_date else self.yc.rolled(ref)
        n = len(self.curves)
        tot = 0.0
        for i, c in enumerate(self.curves):
            if i in killed:
                tot += (1 - self.recovery) / n
                continue
            hc = HazardCurve.from_hazards(c.ref, c.nodes, list(c.hazards() * mult))
            if ref != self.trade_date:
                hc = hc.rolled(ref)
            tot += value(CDS(ref, self.maturity, self.index_coupon, self.recovery), yc, hc).upfront(self.index_coupon) / n
        return tot

    def hedge_ratio(self, bump=0.05):
        """Index notional per unit tranche notional that neutralises a uniform spread move."""
        dt = self.tranche_pv(1 + bump) - self.tranche_pv(1 - bump)
        di = self.index_pv(1 + bump) - self.index_pv(1 - bump)
        return dt / di


def tranche_book_carry(book: TrancheBook, days: int = 91, tranche_notional=10_000_000.0) -> dict:
    """P&L of the hedged book over ``days`` if no name defaults and curves roll forward unchanged.

    Includes the change in marks and the running coupons paid or received.
    """
    hr = book.hedge_ratio()
    t1 = book.trade_date + timedelta(days=days)
    tr_mark = book.tranche_pv(ref=t1) - book.tranche_pv()
    ix_mark = book.index_pv(ref=t1) - book.index_pv()
    paid = [p for p in D.cds_schedule(book.trade_date, book.maturity) if book.trade_date < p.payment <= t1]
    acc = sum(p.accrual for p in paid)
    tranche = tranche_notional * (tr_mark - acc * book.coupon)          # long protection pays coupon
    index = -hr * tranche_notional * (ix_mark - acc * book.index_coupon)  # short protection receives
    return {"hedge_ratio": hr, "tranche": tranche, "index": index, "total": tranche + index}


def tranche_hedge_grid(book: TrancheBook, mults, default_counts, tranche_notional=10_000_000.0):
    """Hedged P&L (long equity protection, short index protection at the delta)."""
    hr = book.hedge_ratio()
    t0, i0 = book.tranche_pv(), book.index_pv()
    # idiosyncratic defaults: the widest names go first
    order = np.argsort([-c.hazards()[0] for c in book.curves])
    grid = np.zeros((len(default_counts), len(mults)))
    for a, k in enumerate(default_counts):
        killed = tuple(int(j) for j in order[:k])
        for b, m in enumerate(mults):
            dt = book.tranche_pv(m, killed) - t0
            di = book.index_pv(m, killed) - i0
            grid[a, b] = tranche_notional * (dt - hr * di)
    return hr, grid
