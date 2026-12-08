"""Reproduce every number and chart in the README.

    python scripts/run_all.py            # full run (~10 minutes, mostly the curve-trade Monte Carlo)
    python scripts/run_all.py --quick    # fewer Monte Carlo paths
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
from datetime import date, timedelta

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from creditengine import dates as D  # noqa: E402
from creditengine.cds import CDS, bootstrap_hazard_curve, quoted_spread_to_upfront, risk, value  # noqa: E402
from creditengine.curves import DiscountCurve, HazardCurve  # noqa: E402
from creditengine.index import IndexOption, basis, black_on_spread, intrinsic_spread, pedersen, skew_adjust  # noqa: E402
from creditengine.market import synthetic_ig_portfolio, usd_curve  # noqa: E402
from creditengine.sim import TrancheBook, curve_trade_mc, tranche_book_carry, tranche_hedge_grid  # noqa: E402
from creditengine.tranche import (Portfolio, base_correlations, compound_correlation,  # noqa: E402
                                  default_count_distribution, default_count_distribution_mixture,
                                  default_count_distribution_t, price_with_base_correlation, tranche_value)

BLUE, ORANGE, AQUA, RED, GREY = "#257de0", "#f47230", "#00b894", "#ec4647", "#666666"
TEXT = "#191919"
plt.rcParams.update({
    "figure.dpi": 140, "font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#bbbbbb", "axes.labelcolor": TEXT, "xtick.color": GREY, "ytick.color": GREY,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.titleweight": "bold",
    "axes.titlesize": 10.5, "legend.frameon": False, "lines.linewidth": 2.0,
})
CH = ROOT / "charts"
RS = ROOT / "results"
TD = date(2026, 12, 1)
R: dict = {"trade_date": TD.isoformat()}


def save(fig, name):
    fig.tight_layout()
    fig.savefig(CH / name, bbox_inches="tight")
    plt.close(fig)


def section(t):
    print(f"\n=== {t} ===", flush=True)


# ---------------------------------------------------------------------------
def validation():
    section("Validation")
    sys.path.insert(0, str(ROOT / "tests"))
    from test_isda_reference import CASES, MARKIT, TD_2009, USD_2009
    from creditengine.curves import bootstrap_discount_curve
    yc = bootstrap_discount_curve(USD_2009)
    diffs = [abs(quoted_spread_to_upfront(TD_2009, T, s, 0.01, yc, Rr) * 1e7 - m) for (T, s, Rr), m in zip(CASES, MARKIT)]
    out = {"markit_cases": len(diffs), "markit_max_abs_diff_usd_on_10mm": max(diffs)}
    try:
        import QuantLib as ql
        from test_vs_quantlib import ql_curves, qd, random_market
        errs = []
        for seed in range(300):
            rng = np.random.default_rng(10_000 + seed)
            td, yc_, hc, ydates, lv, cdates, haz = random_market(rng)
            mat = D.standard_maturity(td, int(rng.choice([1, 3, 5, 7, 10])))
            cpn, rec = float(rng.choice([0.01, 0.05])), float(rng.uniform(0.15, 0.6))
            ycq, hcq = ql_curves(td, ydates, lv, cdates, haz)
            trade = ql.MakeCreditDefaultSwap(qd(mat), cpn, nominal=1.0, side=ql.Protection.Buyer)
            trade.setPricingEngine(ql.IsdaCdsEngine(hcq, rec, ycq))
            v = value(CDS(td, mat, cpn, rec), yc_, hc, quantlib_compat=True)
            errs.append(abs(v.upfront(cpn) - trade.fairUpfront()))
        out.update({"quantlib_cases": len(errs), "quantlib_max_abs_diff_upfront": max(errs)})
    except ImportError:
        pass
    print(out)
    R["validation"] = out


# ---------------------------------------------------------------------------
def single_name(yc):
    section("Single name")
    ten = [1, 2, 3, 5, 7, 10]
    sp = [0.0070, 0.0095, 0.0115, 0.0150, 0.0172, 0.0190]
    mats = [D.standard_maturity(TD, t) for t in ten]
    hc = bootstrap_hazard_curve(TD, mats, sp, yc, 0.4)
    rk = risk(CDS(TD, mats[3], 0.01, 0.4), yc, mats, sp)
    N = 10_000_000
    v = value(CDS(TD, mats[3], 0.01), yc, hc)
    out = {
        "curve_bp": dict(zip(ten, [s * 1e4 for s in sp])),
        "hazards": list(hc.hazards()),
        "trade": "buy $10m 5y protection, 100bp coupon",
        "upfront_pct": v.upfront(0.01) * 100,
        "cash_settlement_usd": v.cash_settlement(0.01) * N,
        "accrued_rebate_usd": 0.01 * v.accrual_frac * N,
        "risky_duration": v.risky_duration(),
        "cs01_usd": rk.cs01 * N, "rr01_usd": rk.rr01 * N, "ir01_usd": rk.ir01 * N,
        "jtd_usd": rk.jtd * N, "theta_1d_usd": rk.theta_1d * N,
    }
    print(out)
    R["single_name"] = out

    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    ax[0].plot(ten, np.array(sp) * 1e4, "o-", color=BLUE, label="Par spread")
    t = np.array([(m - TD).days / 365 for m in mats])
    ax[0].step(np.r_[0, t], np.r_[hc.hazards()[0], hc.hazards()] * 1e4 * 0.6, where="pre", color=ORANGE,
               label="Hazard × (1−R)")
    ax[0].set_xlabel("Years"); ax[0].set_ylabel("bp"); ax[0].set_title("Quotes in, hazard curve out")
    ax[0].legend()
    grid = [TD + timedelta(days=int(d)) for d in np.linspace(0, 3700, 200)]
    ax[1].plot([(g - TD).days / 365 for g in grid], [hc.survival(g) for g in grid], color=BLUE)
    ax[1].set_xlabel("Years"); ax[1].set_title("Survival probability")
    save(fig, "01_single_name_curve.png")


# ---------------------------------------------------------------------------
def index_and_options(yc, names):
    section("Index")
    mats = [D.standard_maturity(TD, n) for n in (3, 5, 7, 10)]
    intr = [intrinsic_spread(names, TD, m, 0.01, yc) for m in mats]
    basis_bp = [1.0, 1.5, 2.0, 2.5]
    quotes = [s + b * 1e-4 for s, b in zip(intr, basis_bp)]
    b5 = basis(names, TD, mats[1], 0.01, yc, quotes[1])
    curves, alphas = skew_adjust(names, TD, mats, quotes, 0.01, yc)
    out = {"tenors": [3, 5, 7, 10], "intrinsic_bp": [x * 1e4 for x in intr], "index_bp": [x * 1e4 for x in quotes],
           "basis_5y_bp": b5.basis_bp, "skew_alphas": alphas}
    print(out)
    R["index"] = out

    section("Index options")
    expiry = date(2027, 3, 17)
    s0 = quotes[1]
    vol = 0.45
    strikes = np.round(np.arange(35, 85, 5) * 1e-4, 6)
    rows = []
    for K in strikes:
        opt = IndexOption(TD, expiry, mats[1], float(K), 0.01)
        ov = pedersen(opt, yc, s0, vol)
        bp, br = black_on_spread(opt, yc, s0, vol)
        rows.append({"strike_bp": K * 1e4, "payer_bp": ov.payer * 1e4, "receiver_bp": ov.receiver * 1e4,
                     "black_payer_bp": bp * 1e4, "black_receiver_bp": br * 1e4,
                     "parity_error": ov.payer - ov.receiver - yc.df(expiry) * (ov.forward_adj - ov.strike_value)})
    ov_atm = pedersen(IndexOption(TD, expiry, mats[1], s0, 0.01), yc, s0, vol)
    R["options"] = {"expiry": expiry.isoformat(), "index_bp": s0 * 1e4, "vol": vol, "rows": rows,
                    "fep_bp": ov_atm.fep * 1e4, "pedersen_forward_bp": ov_atm.forward_spread * 1e4}
    for r in rows:
        print({k: round(v, 3) if k != "parity_error" else v for k, v in r.items()})

    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    ks = [r["strike_bp"] for r in rows]
    ax.plot(ks, [r["payer_bp"] for r in rows], "o-", color=BLUE, label="Payer, Pedersen")
    ax.plot(ks, [r["black_payer_bp"] for r in rows], "o--", color=ORANGE, label="Payer, Black on spread")
    ax.plot(ks, [r["receiver_bp"] for r in rows], "s-", color=AQUA, label="Receiver, Pedersen")
    ax.axvline(s0 * 1e4, color=GREY, lw=1, ls=":")
    ax.text(s0 * 1e4 + 0.6, 2, f"index {s0 * 1e4:.0f}bp", color=GREY, fontsize=8)
    ax.set_xlabel("Strike (bp)"); ax.set_ylabel("Premium (bp upfront)")
    ax.set_title(f"CDX IG 5y options, {expiry:%b %Y} expiry, {vol:.0%} vol")
    ax.legend(loc="center right")
    save(fig, "02_index_options.png")
    return curves


# ---------------------------------------------------------------------------
def tranches(yc, curves):
    section("Tranches")
    m5 = D.standard_maturity(TD, 5)
    pf = Portfolio(TD, m5, curves)
    weights, rhos_m = (0.9, 0.1), (0.15, 0.85)
    market = default_count_distribution_mixture(pf.pd, weights, rhos_m)
    dets = [0.03, 0.07, 0.15, 1.0]
    names_t = ["0-3%", "3-7%", "7-15%", "15-100%"]
    ups, a = [], 0.0
    for d in dets:
        ups.append(tranche_value(pf, yc, a, d, None, market).upfront(0.01))
        a = d
    bc = base_correlations(pf, yc, dets[:3], [0.01] * 3, ups[:3])
    comp = []
    a = 0.0
    for d, u in zip(dets[:3], ups[:3]):
        try:
            comp.append(compound_correlation(pf, yc, a, d, 0.01, u))
        except ValueError:
            comp.append(None)
        a = d
    # bespoke tranche priced off the interpolated base-correlation curve vs the "true" market model
    bespoke = [(0.05, 0.10), (0.10, 0.15)]
    besp = []
    for a, d in bespoke:
        bc_price = price_with_base_correlation(pf, yc, a, d, 0.01, [0.03, 0.07, 0.15], bc)
        true = tranche_value(pf, yc, a, d, None, market).upfront(0.01)
        besp.append({"tranche": f"{a:.0%}-{d:.0%}", "base_corr_upfront_pct": bc_price * 100,
                     "true_upfront_pct": true * 100, "error_bp_of_notional": (bc_price - true) * 1e4})
    t_dist = default_count_distribution_t(pf.pd, 0.2, 5)
    ups_t, a = [], 0.0
    for d in dets[:3]:
        ups_t.append(tranche_value(pf, yc, a, d, None, t_dist).upfront(0.01))
        a = d
    bc_t = base_correlations(pf, yc, dets[:3], [0.01] * 3, ups_t)
    out = {"market_model": f"Gaussian-copula regime mixture: {weights[0]:.0%} at rho={rhos_m[0]}, "
                           f"{weights[1]:.0%} at rho={rhos_m[1]}",
           "tranches": [{"tranche": n, "upfront_pct": u * 100} for n, u in zip(names_t, ups)],
           "base_correlation": dict(zip(names_t[:3], bc)),
           "compound_correlation": dict(zip(names_t[:3], comp)),
           "bespoke": besp,
           "t_copula_base_correlation": dict(zip(names_t[:3], bc_t))}
    print(json.dumps(out, indent=1, default=float))
    R["tranches"] = out

    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.4))
    ax[0].plot([3, 7, 15], np.array(bc) * 100, "o-", color=BLUE, label="Regime-mixture market")
    ax[0].plot([3, 7, 15], np.array(bc_t) * 100, "s--", color=ORANGE, label="Student-t (ν=5) market")
    ax[0].set_xlabel("Detachment (%)"); ax[0].set_ylabel("Base correlation (%)")
    ax[0].set_title("Base-correlation skew"); ax[0].legend()
    k = np.arange(pf.n + 1)
    gauss = default_count_distribution(pf.pd, bc[1])
    ax[1].semilogy(k[:60] * 0.6 / pf.n * 100, np.maximum(market[-1][:60], 1e-12), color=BLUE, label="Market (mixture)")
    ax[1].semilogy(k[:60] * 0.6 / pf.n * 100, np.maximum(gauss[-1][:60], 1e-12), color=ORANGE, ls="--",
                   label=f"Gaussian, ρ={bc[1]:.2f}")
    for x in (3, 7, 15):
        ax[1].axvline(x, color="#cccccc", lw=0.8)
    ax[1].set_xlabel("5y portfolio loss (%)"); ax[1].set_ylabel("Probability")
    ax[1].set_title("Loss distribution: the fat tail drives the skew"); ax[1].legend()
    ax[1].set_ylim(1e-6, 1)
    save(fig, "03_base_correlation.png")
    return pf


# ---------------------------------------------------------------------------
def curve_trade(yc, n_paths):
    section("Curve trade Monte Carlo")
    ten = [1, 2, 3, 5, 7, 10]
    sp = [0.0070, 0.0095, 0.0115, 0.0150, 0.0172, 0.0190]
    mats = [D.standard_maturity(TD, t) for t in ten]
    hc = bootstrap_hazard_curve(TD, mats, sp, yc, 0.4)
    th = [((m - TD).days / 365, h) for m, h in zip(mats, hc.hazards())]
    res = []
    for hedge in ("cs01", "jtd"):
        t0 = time.time()
        r = curve_trade_mc(TD, yc, th, hedge=hedge, n_paths=n_paths, seed=11)
        s = r.summary()
        s["max_explain_error_usd"] = r.max_explain_error
        s["seconds"] = time.time() - t0
        print({k: (round(v, 1) if isinstance(v, (float, np.floating)) else v) for k, v in s.items()})
        res.append((r, s))
    R["curve_trade"] = {"n_paths": n_paths, "results": [s for _, s in res]}
    np.savez_compressed(RS / "curve_trade_pnl.npz", **{s["hedge"]: r.pnl for r, s in res})

    plot_curve_trade([s for _, s in res], [r.pnl for r, _ in res])


def plot_curve_trade(summ, pnls):
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.4))
    bins = np.linspace(-1.5e6, 7e6, 86)
    for s, pnl, c in zip(summ, pnls, (BLUE, ORANGE)):
        ax[0].hist(np.clip(pnl, bins[0], bins[-1]) / 1e3, bins=bins / 1e3, color=c, alpha=0.55, label=s["hedge"])
    ax[0].set_yscale("log"); ax[0].set_xlabel("1-year P&L (\\$k)"); ax[0].set_ylabel("Paths")
    ax[0].set_title("Same trade, two hedge ratios"); ax[0].legend(loc="upper left")
    ax[0].annotate("default paths\n(CS01-neutral is\nnet long protection)", xy=(6200, 5), xytext=(2600, 25),
                   fontsize=8, color=GREY, arrowprops=dict(arrowstyle="->", color=GREY, lw=0.8))
    parts = ["carry", "delta", "convexity", "default P&L"]
    x = np.arange(len(parts))
    for j, (s, c) in enumerate(zip(summ, (BLUE, ORANGE))):
        ax[1].bar(x + (j - 0.5) * 0.38, [s[p] / 1e3 for p in parts], width=0.36, color=c, label=s["hedge"])
    ax[1].axhline(0, color=GREY, lw=0.8)
    ax[1].set_xticks(x, ["Carry", "Spread delta", "Convexity", "Default"])
    ax[1].set_ylabel("Mean P&L (\\$k)"); ax[1].set_title("P&L attribution (mean over paths)"); ax[1].legend()
    save(fig, "04_curve_trade.png")


# ---------------------------------------------------------------------------
def tranche_hedge(yc, curves):
    section("Delta-hedged equity tranche")
    m5 = D.standard_maturity(TD, 5)
    book = TrancheBook(TD, m5, curves, yc)
    mults = [0.5, 0.75, 0.9, 1.0, 1.1, 1.25, 1.5, 2.0]
    counts = [0, 1, 2, 3, 5]
    hr, grid = tranche_hedge_grid(book, mults, counts)
    carry = tranche_book_carry(book, 91)
    rho_up = 1e7 * (book.tranche_pv(rho_shift=0.05) - book.tranche_pv())
    out = {"hedge_ratio": hr, "spread_multipliers": mults, "defaults": counts, "grid_usd": grid.tolist(),
           "carry_3m_usd": carry, "corr_plus5_usd": rho_up}
    print(json.dumps({k: v for k, v in out.items() if k != "grid_usd"}, default=float))
    print(np.round(grid / 1e3))
    R["tranche_hedge"] = out

    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    cmap = LinearSegmentedColormap.from_list("div", [RED, "#efefef", BLUE])
    lim = np.abs(grid).max()
    im = ax.imshow(grid / 1e3, cmap=cmap, vmin=-lim / 1e3, vmax=lim / 1e3, aspect="auto")
    ax.set_xticks(range(len(mults)), [f"{(m - 1) * 100:+.0f}%" for m in mults])
    ax.set_yticks(range(len(counts)), counts)
    ax.set_xlabel("Index spread move"); ax.set_ylabel("Idiosyncratic defaults")
    ax.grid(False)
    for i in range(len(counts)):
        for j in range(len(mults)):
            ax.text(j, i, f"{grid[i, j] / 1e3:,.0f}", ha="center", va="center", fontsize=8, color=TEXT)
    ax.set_title(f"Hedged equity tranche P&L (\\$k): long \\$10m 0-3% protection, short {hr:.1f}× index")
    fig.colorbar(im, ax=ax, label="\\$k", shrink=0.85)
    save(fig, "05_tranche_hedge_grid.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--replot-curve-trade", action="store_true", help="redraw chart 4 from saved results")
    args = ap.parse_args()
    if args.replot_curve_trade:
        res = json.loads((RS / "results.json").read_text())["curve_trade"]["results"]
        z = np.load(RS / "curve_trade_pnl.npz")
        plot_curve_trade(res, [z[s["hedge"]] for s in res])
        return
    CH.mkdir(exist_ok=True); RS.mkdir(exist_ok=True)
    t0 = time.time()
    yc = usd_curve(TD)
    names = synthetic_ig_portfolio(TD, yc)
    validation()
    single_name(yc)
    curves = index_and_options(yc, names)
    tranches(yc, curves)
    tranche_hedge(yc, curves)
    curve_trade(yc, 200 if args.quick else 1000)
    # sections 11-12 (real-data structural study and CVA chart) live in research/
    import subprocess
    import sys as _sys
    for script in ("research/equity_credit.py", "research/cva_wrong_way.py"):
        subprocess.run([_sys.executable, str(pathlib.Path(__file__).resolve().parents[1] / script)], check=True)
    R["runtime_seconds"] = time.time() - t0
    (RS / "results.json").write_text(json.dumps(R, indent=1, default=float))
    print(f"\nDone in {R['runtime_seconds']:.0f}s")


if __name__ == "__main__":
    main()
