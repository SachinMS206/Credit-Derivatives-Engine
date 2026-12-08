"""Adjoint (AAD) risk for ISDA CDS with JAX.

The ISDA legs are re-expressed as a pure function of the hazard rates, using
the same exact integrals as ``cds.py``. JAX's reverse mode then gives the
derivative of a trade's PV to every hazard node in one backward pass, and
bucketed CS01 to the quoted par spreads follows from the implicit-function
theorem through the bootstrap:

    R_i(h, s_i) = clean PV of the par CDS quoted at tenor i  (= 0 on the curve)
    dh/ds = -(dR/dh)^-1 dR/ds,      dPV/ds = (dPV/dh) dh/ds,

with dR_i/ds_i = -(clean risky annuity of instrument i). This replaces one
full re-bootstrap per tenor (the bump-and-reprice in ``cds.bucketed_cs01``)
with a single Jacobian solve, and gives exact derivatives instead of 1bp
finite differences. Requires ``jax`` (``pip install creditengine[aad]``).

Discount factors are treated as fixed inputs; only credit risk is
differentiated here.
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np

from . import cds as C
from .curves import DiscountCurve, HazardCurve

try:
    import jax
    import jax.numpy as jnp
    jax.config.update("jax_enable_x64", True)
except ImportError as e:  # pragma: no cover
    raise ImportError("creditengine.aad needs jax: pip install 'creditengine[aad]'") from e

HALF_DAY = C.HALF_DAY


@dataclass
class _Plan:
    """Everything about one CDS on one discount curve that does not depend on hazards."""
    B: np.ndarray            # log Q(eval points) = B @ hazards
    P: np.ndarray            # discount factors at eval points
    t: np.ndarray            # ACT/365F times of eval points
    prot_pairs: np.ndarray   # (k, 2) indices into eval points
    cpn_idx: np.ndarray      # survival index for each unpaid coupon
    cpn_w: np.ndarray        # accrual x DF(payment) for each unpaid coupon
    aod_pairs: np.ndarray    # (m, 2) index pairs for accrual-on-default sub-segments
    aod_tstart: np.ndarray   # (m,) accrual start time (with the half-day bias)
    recovery: float
    accrual_frac: float
    df_settle: float


def _unit_log_survival(td: date, node_dates: Sequence[date], ts: np.ndarray) -> np.ndarray:
    """B such that log Q(ts) = B @ h for a piecewise-flat curve on node_dates (it is linear in h)."""
    n = len(node_dates)
    B = np.zeros((len(ts), n))
    for j in range(n):
        e = np.zeros(n)
        e[j] = 1.0
        hc = HazardCurve.from_hazards(td, list(node_dates), list(e))
        B[:, j] = [hc._log_at(float(x)) for x in ts]
    return B


def plan(cds: C.CDS, yc: DiscountCurve, node_dates: Sequence[date]) -> _Plan:
    """Mirror of ``cds.protection_leg`` and ``cds.premium_leg_rpv01`` (ISDA conventions)."""
    nodes = sorted(set(yc.nodes) | set(node_dates))
    pts: list[date] = []
    idx: dict[date, int] = {}

    def ix(d: date) -> int:
        if d not in idx:
            idx[d] = len(pts)
            pts.append(d)
        return idx[d]

    eff = cds.stepin
    # protection leg
    d0 = eff - timedelta(days=1)
    seg_ends = [d for d in nodes[bisect_right(nodes, eff):] if d < cds.maturity] + [cds.maturity]
    prot_pairs, prev = [], d0
    for d1 in seg_ends:
        prot_pairs.append((ix(prev), ix(d1)))
        prev = d1
    # premium leg
    cpn_idx, cpn_w, aod_pairs, aod_ts = [], [], [], []
    last = cds.periods[-1]
    for p in cds.periods:
        obs = p.accrual_end if p is last else p.accrual_end - timedelta(days=1)
        if p.payment > eff:
            cpn_idx.append(ix(obs))
            cpn_w.append(p.accrual * yc.df(p.payment))
        if p.accrual_end <= eff:
            continue
        start = max(p.accrual_start, eff) - timedelta(days=1)
        tstart = yc.time(p.accrual_start - timedelta(days=1)) - HALF_DAY
        local = [start] + nodes[bisect_right(nodes, start):bisect_left(nodes, obs)] + [obs]
        for a, b in zip(local, local[1:]):
            aod_pairs.append((ix(a), ix(b)))
            aod_ts.append(tstart)
    ts = np.array([yc.time(d) for d in pts])
    return _Plan(
        B=_unit_log_survival(cds.trade_date, node_dates, ts),
        P=np.array([yc.df(d) for d in pts]), t=ts,
        prot_pairs=np.array(prot_pairs), cpn_idx=np.array(cpn_idx), cpn_w=np.array(cpn_w),
        aod_pairs=np.array(aod_pairs).reshape(-1, 2), aod_tstart=np.array(aod_ts),
        recovery=cds.recovery, accrual_frac=cds.accrued_days() / 360.0, df_settle=yc.df(cds.cash_settle))


def _safe_ratio_terms(fh):
    """Avoid NaN gradients from the branch jnp.where does not take."""
    small = fh < 1e-4
    return small, jnp.where(small, 1.0, fh)


def legs(h, pl: _Plan):
    """(protection, risky annuity) as differentiable functions of the hazards."""
    Q = jnp.exp(pl.B @ h)
    P, t = pl.P, pl.t
    # protection
    i0, i1 = pl.prot_pairs[:, 0], pl.prot_pairs[:, 1]
    f = jnp.log(P[i0]) - jnp.log(P[i1])
    hh = jnp.log(Q[i0]) - jnp.log(Q[i1])
    fh = f + hh
    small, fhs = _safe_ratio_terms(fh)
    taylor = P[i0] * Q[i0] * hh * (1 - 0.5 * fh + fh * fh / 6 - fh ** 3 / 24 + fh ** 4 / 120)
    exact = hh / fhs * (P[i0] * Q[i0] - P[i1] * Q[i1])
    prot = (1 - pl.recovery) * jnp.sum(jnp.where(small, taylor, exact))
    # coupons
    coupons = jnp.sum(pl.cpn_w * Q[pl.cpn_idx])
    # accrual on default
    a0, a1 = pl.aod_pairs[:, 0], pl.aod_pairs[:, 1]
    t0, t1, ts = t[a0], t[a1], pl.aod_tstart
    P0, P1, Q0, Q1 = P[a0], P[a1], Q[a0], Q[a1]
    f = jnp.log(P0) - jnp.log(P1)
    hh = jnp.log(Q0) - jnp.log(Q1)
    fh = f + hh
    small, fhs = _safe_ratio_terms(fh)
    fh2 = fh * fh
    taylor = hh * P0 * Q0 * ((t0 - ts) * (1 - 0.5 * fh + fh2 / 6 - fh2 * fh / 24)
                             + (t1 - t0) * (0.5 - fh / 3 + fh2 / 8 - fh2 * fh / 30))
    exact = (hh / fhs) * ((t1 - t0) * ((P0 * Q0 - P1 * Q1) / fhs - P1 * Q1) + (t0 - ts) * (P0 * Q0 - P1 * Q1))
    aod = jnp.sum(jnp.where(small, taylor, exact)) * 365.0 / 360.0
    return prot, coupons + aod


def clean_pv(h, pl: _Plan, coupon: float):
    prot, ann = legs(h, pl)
    return prot - coupon * ann + coupon * pl.accrual_frac * pl.df_settle


# ---------------------------------------------------------- batched books ----

_FIELDS = ("B", "P", "t", "prot_pairs", "prot_mask", "cpn_idx", "cpn_w", "aod_pairs", "aod_mask",
           "aod_tstart", "recovery", "accrual_frac", "df_settle", "coupon")


def stack(plans: Sequence[_Plan], coupons: Sequence[float]) -> dict:
    """Pad plans to common shapes (masked) so a whole book compiles once."""
    ne = max(p.B.shape[0] for p in plans)
    npr = max(len(p.prot_pairs) for p in plans)
    nc = max(len(p.cpn_idx) for p in plans)
    na = max(len(p.aod_pairs) for p in plans)

    def pad(a, n, fill=0):
        a = np.asarray(a)
        width = [(0, n - a.shape[0])] + [(0, 0)] * (a.ndim - 1)
        return np.pad(a, width, constant_values=fill)

    out: dict[str, list] = {k: [] for k in _FIELDS}
    for p, c in zip(plans, coupons):
        out["B"].append(pad(p.B, ne))
        out["P"].append(pad(p.P, ne, 1.0))
        out["t"].append(pad(p.t, ne))
        out["prot_pairs"].append(pad(p.prot_pairs, npr))
        out["prot_mask"].append(pad(np.ones(len(p.prot_pairs)), npr))
        out["cpn_idx"].append(pad(p.cpn_idx, nc))
        out["cpn_w"].append(pad(p.cpn_w, nc))
        out["aod_pairs"].append(pad(p.aod_pairs, na))
        out["aod_mask"].append(pad(np.ones(len(p.aod_pairs)), na))
        out["aod_tstart"].append(pad(p.aod_tstart, na))
        out["recovery"].append(p.recovery)
        out["accrual_frac"].append(p.accrual_frac)
        out["df_settle"].append(p.df_settle)
        out["coupon"].append(c)
    return {k: jnp.asarray(np.array(v)) for k, v in out.items()}


def _pv_padded(h, a):
    Q = jnp.exp(a["B"] @ h)
    P, t = a["P"], a["t"]
    i0, i1 = a["prot_pairs"][:, 0], a["prot_pairs"][:, 1]
    f = jnp.log(P[i0]) - jnp.log(P[i1])
    hh = jnp.log(Q[i0]) - jnp.log(Q[i1])
    fh = f + hh
    small, fhs = _safe_ratio_terms(fh)
    taylor = P[i0] * Q[i0] * hh * (1 - 0.5 * fh + fh * fh / 6 - fh ** 3 / 24 + fh ** 4 / 120)
    exact = hh / fhs * (P[i0] * Q[i0] - P[i1] * Q[i1])
    prot = (1 - a["recovery"]) * jnp.sum(a["prot_mask"] * jnp.where(small, taylor, exact))
    coupons = jnp.sum(a["cpn_w"] * Q[a["cpn_idx"]])
    a0, a1 = a["aod_pairs"][:, 0], a["aod_pairs"][:, 1]
    t0, t1, ts = t[a0], t[a1], a["aod_tstart"]
    P0, P1, Q0, Q1 = P[a0], P[a1], Q[a0], Q[a1]
    f = jnp.log(P0) - jnp.log(P1)
    hh = jnp.log(Q0) - jnp.log(Q1)
    fh = f + hh
    small, fhs = _safe_ratio_terms(fh)
    fh2 = fh * fh
    taylor = hh * P0 * Q0 * ((t0 - ts) * (1 - 0.5 * fh + fh2 / 6 - fh2 * fh / 24)
                             + (t1 - t0) * (0.5 - fh / 3 + fh2 / 8 - fh2 * fh / 30))
    exact = (hh / fhs) * ((t1 - t0) * ((P0 * Q0 - P1 * Q1) / fhs - P1 * Q1) + (t0 - ts) * (P0 * Q0 - P1 * Q1))
    aod = jnp.sum(a["aod_mask"] * jnp.where(small, taylor, exact)) * 365.0 / 360.0
    c = a["coupon"]
    return prot - c * (coupons + aod) + c * a["accrual_frac"] * a["df_settle"]


@jax.jit
def book_pv_and_grads(h, stacked):
    """PV and hazard gradient of every trade in a padded book, in one compiled call."""
    return jax.vmap(jax.value_and_grad(_pv_padded), in_axes=(None, 0))(h, stacked)


def book_bucketed_cs01(trades: Sequence[C.CDS], yc: DiscountCurve, maturities: Sequence[date],
                       spreads: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    """(PVs, bucketed CS01 matrix [trade x tenor]) for a book on one credit curve."""
    td = trades[0].trade_date
    rec = trades[0].recovery
    hc = C.bootstrap_hazard_curve(td, maturities, spreads, yc, rec)
    h = jnp.asarray(hc.hazards())
    insts = [C.CDS(td, m, s, rec) for m, s in zip(maturities, spreads)]
    all_plans = [plan(c, yc, maturities) for c in list(trades) + insts]
    coupons = [c.coupon for c in trades] + list(spreads)
    pv, g = book_pv_and_grads(h, stack(all_plans, coupons))
    pv, g = np.asarray(pv), np.asarray(g)
    n = len(trades)
    J = g[n:]
    dRds = np.array([-(float(legs(h, p)[1]) - p.accrual_frac * p.df_settle) for p in all_plans[n:]])
    dh_ds = -np.linalg.solve(J, np.diag(dRds))
    return pv[:n], g[:n] @ dh_ds * 1e-4


@dataclass
class AADRisk:
    pv: float
    dpv_dhazard: np.ndarray     # derivative of PV to each hazard node
    bucketed_cs01: np.ndarray   # PV change per +1bp of each quoted par spread (first order)


def bucketed_cs01(cds: C.CDS, yc: DiscountCurve, maturities: Sequence[date],
                  spreads: Sequence[float]) -> AADRisk:
    """Bucketed CS01 by adjoint differentiation and the implicit-function theorem."""
    td = cds.trade_date
    hc = C.bootstrap_hazard_curve(td, maturities, spreads, yc, cds.recovery)
    h = jnp.asarray(hc.hazards())
    trade = plan(cds, yc, maturities)
    pv, g = jax.value_and_grad(clean_pv)(h, trade, cds.coupon)
    # Jacobian of the par instruments' PVs to the hazards, and their spread sensitivities
    insts = [plan(C.CDS(td, m, s, cds.recovery), yc, maturities) for m, s in zip(maturities, spreads)]
    J = np.vstack([np.asarray(jax.grad(clean_pv)(h, p, s)) for p, s in zip(insts, spreads)])
    dRds = np.array([-(float(legs(h, p)[1]) - p.accrual_frac * p.df_settle) for p in insts])
    dh_ds = -np.linalg.solve(J, np.diag(dRds))
    return AADRisk(float(pv), np.asarray(g), np.asarray(g) @ dh_ds * 1e-4)
