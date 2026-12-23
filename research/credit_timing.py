"""Systematic credit timing, exactly as pre-registered in PREREGISTRATION.md.

    python research/credit_timing.py          # full study -> research/results.json, charts
    python research/credit_timing.py --live   # today's signal -> research/forward_log.jsonl (hash-chained)

Implementation note (not a tuning choice): FRED series (VIX, Moody's Baa,
10y Treasury) are lagged one extra trading day before use, because FRED
publishes some of them the morning after. This only makes the test harder.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parent))

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "research"

BOOKS = {"HY": ("HYG", "IEI"), "IG": ("LQD", "IEF"), "HY_JNK": ("JNK", "IEI")}
VOL_TARGET, MAX_GROSS, COST_BP, BORROW = 0.10, 2.0, 3.0, 0.005
PERIODS = {"development": ("1900-01-01", "2019-12-31"), "validation": ("2020-01-01", "2023-12-31"),
           "holdout": ("2024-01-01", "2100-01-01")}
SIGNALS = ["equity_momentum", "credit_momentum", "vol_regime", "value"]
N_TRIALS = 18


def market_file(name: str) -> Path:
    """The full private file when it is here (data/private/, never committed), else the shared one."""
    private = DATA / "private" / name
    return private if private.exists() else DATA / name


def load() -> pd.DataFrame:
    etf = pd.read_csv(market_file("etf_daily.csv"), parse_dates=["date"]).set_index("date")
    fred = pd.read_csv(market_file("fred.csv"), parse_dates=["date"]).set_index("date")
    fred = fred[["vix", "moodys_baa", "ust_10y"]].reindex(etf.index.union(fred.index)).ffill()
    fred = fred.reindex(etf.index).shift(1)  # publication lag
    return etf.join(fred)


def book_frame(df: pd.DataFrame, credit: str, hedge: str) -> pd.DataFrame:
    px = df[[f"{credit}_adj", f"{hedge}_adj", "SPY_adj"]].dropna()
    r = px.pct_change().dropna()
    rc, rh = r[f"{credit}_adj"], r[f"{hedge}_adj"]
    beta = (rc.rolling(252).cov(rh) / rh.rolling(252).var()).shift(1)
    x = (rc - beta * rh).dropna()
    out = pd.DataFrame({"x": x})
    spy20 = px["SPY_adj"].pct_change(20)
    out["equity_momentum"] = (spy20 / spy20.rolling(252).std()).reindex(out.index)
    cm = x.rolling(60).sum()
    out["credit_momentum"] = cm / cm.rolling(252).std()
    vix = df["vix"].reindex(out.index)
    out["vol_regime"] = -(vix - vix.rolling(252).mean()) / vix.rolling(252).std()
    spread = (df["moodys_baa"] - df["ust_10y"]).reindex(out.index)
    out["value"] = (spread - spread.rolling(756).mean()) / spread.rolling(756).std()
    for s in SIGNALS:
        out[s] = out[s].clip(-2, 2)
    out["combined"] = out[SIGNALS].mean(axis=1, skipna=False).clip(-1, 1)
    out["vol63"] = x.rolling(63).std() * math.sqrt(252)
    out = out.iloc[252:]                     # warm-up after inception
    return out.dropna(subset=["vol63"])


def run_strategy(b: pd.DataFrame, signal: str | None) -> pd.Series:
    """Daily net returns. signal=None is the always-long benchmark."""
    sig = pd.Series(1.0, index=b.index) if signal is None else b[signal]
    target = (sig * (VOL_TARGET / b["vol63"])).clip(-MAX_GROSS, MAX_GROSS)
    fridays = b.index.to_series().groupby(b.index.to_period("W-FRI")).transform("max") == b.index.to_series()
    decided = target.where(fridays).ffill().fillna(0.0)
    executed = decided.shift(1).fillna(0.0)          # traded at the close of t+1
    held = executed.shift(1).fillna(0.0)             # earns the return of t+2
    cost = executed.diff().abs().fillna(executed.abs()) * COST_BP / 1e4
    borrow = (-held).clip(lower=0) * BORROW / 252
    return held * b["x"] - cost - borrow


def sharpe(r: pd.Series) -> float:
    r = r.dropna()
    return float(r.mean() / r.std() * math.sqrt(252)) if r.std() > 0 else 0.0


def max_dd(r: pd.Series) -> float:
    eq = (1 + r).cumprod()
    return float((eq / eq.cummax() - 1).min())


def deflated_sharpe(r: pd.Series, sr_trials_daily: np.ndarray, n_trials: int) -> float:
    """Bailey & Lopez de Prado (2014) DSR with the expected max Sharpe of n trials."""
    r = r.dropna()
    T = len(r)
    sr = r.mean() / r.std()
    g = 0.5772156649
    var = np.var(sr_trials_daily, ddof=1)
    e_max = math.sqrt(var) * ((1 - g) * norm.ppf(1 - 1 / n_trials) + g * norm.ppf(1 - 1 / (n_trials * math.e)))
    sk = float(((r - r.mean()) ** 3).mean() / r.std() ** 3)
    ku = float(((r - r.mean()) ** 4).mean() / r.std() ** 4)
    z = (sr - e_max) * math.sqrt(T - 1) / math.sqrt(1 - sk * sr + (ku - 1) / 4 * sr ** 2)
    return float(norm.cdf(z))


def stationary_bootstrap_diff(a: pd.Series, b: pd.Series, reps=2000, mean_block=20, seed=0):
    """95% CI of Sharpe(a) - Sharpe(b), paired stationary bootstrap (Politis & Romano 1994)."""
    rng = np.random.default_rng(seed)
    A, B = a.values, b.values
    n = len(A)
    p = 1 / mean_block
    diffs = np.empty(reps)
    for k in range(reps):
        idx = np.empty(n, dtype=int)
        i = rng.integers(n)
        for t in range(n):
            if t and rng.random() < p:
                i = rng.integers(n)
            idx[t] = i
            i = (i + 1) % n
        sa, sb = A[idx], B[idx]
        diffs[k] = (sa.mean() / sa.std() - sb.mean() / sb.std()) * math.sqrt(252)
    return float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975))


def study() -> dict:
    df = load()
    results: dict = {"run": datetime.now(timezone.utc).isoformat(timespec="seconds"), "books": {}}
    all_returns = {}
    for book, (c, h) in BOOKS.items():
        b = book_frame(df, c, h)
        strat = {s: run_strategy(b, s) for s in SIGNALS + ["combined"]}
        strat["benchmark"] = run_strategy(b, None)
        all_returns[book] = (b, strat)
    sr_trials = np.array([r.mean() / r.std() for _, (_, st) in all_returns.items() for r in st.values()])
    for book, (b, strat) in all_returns.items():
        rows = {}
        for name, r in strat.items():
            per = {}
            for p, (a, z) in PERIODS.items():
                rp = r[(r.index >= a) & (r.index <= z)]
                per[p] = {"sharpe": sharpe(rp), "ann_return": float(rp.mean() * 252),
                          "ann_vol": float(rp.std() * math.sqrt(252)), "days": int(len(rp))}
            rows[name] = {"periods": per, "full_sharpe": sharpe(r), "max_drawdown": max_dd(r),
                          "deflated_sharpe": deflated_sharpe(r, sr_trials, N_TRIALS),
                          "hit_rate": float((r[r != 0] > 0).mean())}
        lo, hi = stationary_bootstrap_diff(strat["combined"], strat["benchmark"])
        rows["combined"]["sharpe_minus_benchmark_ci95"] = [lo, hi]
        results["books"][book] = {"credit": BOOKS[book][0], "hedge": BOOKS[book][1],
                                  "start": b.index[0].date().isoformat(), "end": b.index[-1].date().isoformat(),
                                  "strategies": rows,
                                  "signal_correlation": b[SIGNALS].corr().round(3).to_dict()}
    hy = results["books"]["HY"]["strategies"]
    c, bm = hy["combined"], hy["benchmark"]
    checks = {
        "positive_in_every_period": all(c["periods"][p]["sharpe"] > 0 for p in PERIODS),
        "beats_benchmark_in_holdout": c["periods"]["holdout"]["sharpe"] > bm["periods"]["holdout"]["sharpe"],
        "deflated_sharpe_ge_0.95": c["deflated_sharpe"] >= 0.95,
        "bootstrap_ci_excludes_zero": c["sharpe_minus_benchmark_ci95"][0] > 0,
    }
    results["pass_criteria"] = checks
    results["verdict"] = "edge" if all(checks.values()) else "no robust edge"
    _charts(all_returns)
    (OUT / "results.json").write_text(json.dumps(results, indent=1))
    return results


def _charts(all_returns) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": "#e6e6e6", "font.size": 9.5, "figure.dpi": 140, "legend.frameon": False})
    b, st = all_returns["HY"]
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    for name, col, lw in (("combined", "#257de0", 2.0), ("benchmark", "#666666", 1.6), ("equity_momentum", "#f47230", 1.2),
                          ("credit_momentum", "#00b894", 1.2), ("vol_regime", "#9b59b6", 1.2), ("value", "#c0a000", 1.2)):
        ax.plot((1 + st[name]).cumprod(), color=col, lw=lw, label=name.replace("_", " "))
    for x in ("2020-01-01", "2024-01-01"):
        ax.axvline(pd.Timestamp(x), color="#bbbbbb", lw=1, ls="--")
    ax.set_yscale("log")
    from matplotlib.ticker import FuncFormatter, LogLocator
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(0.5, 0.75, 1.0, 1.5, 2.0, 3.0)))
    ax.yaxis.set_minor_locator(LogLocator(base=10, subs=()))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:g}"))
    ax.set_title("HY (HYG hedged with IEI): growth of $1 at 10% vol, net of costs")
    ax.text(pd.Timestamp("2020-02-01"), ax.get_ylim()[1] * 0.85, "validation", color="#888888", fontsize=8)
    ax.text(pd.Timestamp("2024-02-01"), ax.get_ylim()[1] * 0.85, "holdout", color="#888888", fontsize=8)
    ax.legend(ncol=3, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(ROOT / "charts" / "06_credit_timing.png", bbox_inches="tight")
    plt.close(fig)


def live_signal() -> dict:
    """Append today's HY signal to the hash-chained forward log (once per data date)."""
    df = load()
    b = book_frame(df, *BOOKS["HY"])
    last = b.iloc[-1]
    rec = {"date": b.index[-1].date().isoformat(),
           "signals": {s: round(float(last[s]), 4) for s in SIGNALS},
           "combined": round(float(last["combined"]), 4),
           "target_position": round(float(np.clip(last["combined"] * VOL_TARGET / last["vol63"], -MAX_GROSS, MAX_GROSS)), 4),
           "published": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    try:  # Study 2's best candidate (did not pass; tracked forward so the live record can settle it)
        import study2
        pos = study2.raw_positions(b, df["SPY_adj"].pct_change()).iloc[-1]
        rec["study2_E_target_position"] = round(float(np.clip(pos["E_ensemble"] * VOL_TARGET / last["vol63"],
                                                              -MAX_GROSS, MAX_GROSS)), 4)
    except Exception:  # noqa: BLE001
        pass
    try:  # Study 3's most consistent candidate (did not pass): NFCI financial-conditions filter
        import study3
        m = study3.macro_multipliers(b.index)["S09"].iloc[-1]
        rec["study3_NFCI_target_position"] = round(float(np.clip(m * VOL_TARGET / last["vol63"], -MAX_GROSS, MAX_GROSS)), 4)
    except Exception:  # noqa: BLE001
        pass
    log = OUT / "forward_log.jsonl"
    lines = log.read_text().splitlines() if log.exists() else []
    prev = json.loads(lines[-1]) if lines else None
    if prev and prev["date"] == rec["date"]:
        return prev
    rec["prev_hash"] = prev["hash"] if prev else "genesis"
    body = json.dumps({k: v for k, v in rec.items() if k != "published"}, sort_keys=True)
    rec["hash"] = hashlib.sha256(body.encode()).hexdigest()
    with open(log, "a") as f:
        f.write(json.dumps(rec) + "\n")
    return rec


def verify_log(path: Path = OUT / "forward_log.jsonl") -> bool:
    prev = "genesis"
    for line in path.read_text().splitlines():
        rec = json.loads(line)
        if rec["prev_hash"] != prev:
            return False
        body = json.dumps({k: v for k, v in rec.items() if k not in ("published", "hash")}, sort_keys=True)
        if hashlib.sha256(body.encode()).hexdigest() != rec["hash"]:
            return False
        prev = rec["hash"]
    return True


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true")
    a = ap.parse_args()
    if a.live:
        print(json.dumps(live_signal()))
    else:
        r = study()
        print(json.dumps({"verdict": r["verdict"], "pass_criteria": r["pass_criteria"]}, indent=1))
