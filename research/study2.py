"""Study 2, exactly as pre-registered in PREREGISTRATION_2.md.

    python research/study2.py   -> research/results_study2.json, charts/07_study2.png

Implementation notes (fixed before the fresh data was downloaded):
* E averages the A-D positions; because C trades on calendar dates, E is
  rebalanced daily like C.
* The pooled fresh-book series is the equal-weight average of the three
  books' daily returns on dates where all three exist.
"""
from __future__ import annotations

import json
import math
from datetime import datetime, timezone

import numpy as np
import pandas as pd

import credit_timing as ct

SEEN = {"HY": ("HYG", "IEI"), "IG": ("LQD", "IEF")}
FRESH = {"ANGL": ("ANGL", "IEI"), "BKLN": ("BKLN", "SHY"), "EMB": ("EMB", "IEF")}
STRATS = ["A_trend", "B_vol_managed", "C_turn_of_month", "D_equity_catch_up", "E_ensemble"]
N_TRIALS = 43


def raw_positions(b: pd.DataFrame, spy_ret: pd.Series) -> pd.DataFrame:
    x = b["x"]
    pos = pd.DataFrame(index=b.index)
    pos["A_trend"] = (x.rolling(252).sum() > 0).astype(float).where(x.rolling(252).count() == 252)
    var21 = x.rolling(21).var()
    pos["B_vol_managed"] = (var21.expanding(252).median() / var21).clip(upper=2.0)
    month = b.index.to_period("M")
    s = pd.Series(1, index=b.index)
    rank_fwd = s.groupby(month).cumsum()
    rank_bwd = s[::-1].groupby(month[::-1]).cumsum()[::-1]
    pos["C_turn_of_month"] = ((rank_fwd <= 3) | (rank_bwd <= 3)).astype(float)
    r = spy_ret.reindex(b.index)
    beta = (x.rolling(252).cov(r) / r.rolling(252).var()).shift(1)
    resid = x - beta * r
    s20 = resid.rolling(20).sum()
    z = (s20 - s20.rolling(252).mean()) / s20.rolling(252).std()
    pos["D_equity_catch_up"] = (1 - z / 2).clip(0, 2)
    pos["E_ensemble"] = pos[STRATS[:4]].mean(axis=1, skipna=False)
    return pos


def run(b: pd.DataFrame, raw: pd.Series | None, daily: bool) -> pd.Series:
    """Same execution as Study 1: vol target, cap, one-day lag, costs. raw=None -> benchmark."""
    sig = pd.Series(1.0, index=b.index) if raw is None else raw
    target = (sig * (ct.VOL_TARGET / b["vol63"])).clip(-ct.MAX_GROSS, ct.MAX_GROSS)
    if daily:
        decided = target.fillna(0.0)
    else:
        fridays = b.index.to_series().groupby(b.index.to_period("W-FRI")).transform("max") == b.index.to_series()
        decided = target.where(fridays).ffill().fillna(0.0)
    executed = decided.shift(1).fillna(0.0)
    held = executed.shift(1).fillna(0.0)
    cost = executed.diff().abs().fillna(executed.abs()) * ct.COST_BP / 1e4
    borrow = (-held).clip(lower=0) * ct.BORROW / 252
    return held * b["x"] - cost - borrow


def book_returns(df: pd.DataFrame, credit: str, hedge: str) -> dict[str, pd.Series]:
    b = ct.book_frame(df, credit, hedge)
    spy = df["SPY_adj"].pct_change()
    pos = raw_positions(b, spy)
    out = {s: run(b, pos[s], daily=s in ("C_turn_of_month", "E_ensemble")) for s in STRATS}
    out["benchmark"] = run(b, None, daily=False)
    start = max(p.first_valid_index() for p in (pos[s] for s in STRATS))
    return {k: v[v.index >= start] for k, v in out.items()}


def study() -> dict:
    df = ct.load()
    books = {k: book_returns(df, *v) for k, v in {**SEEN, **FRESH}.items()}
    pooled = {}
    for s in STRATS + ["benchmark"]:
        frame = pd.concat([books[k][s] for k in FRESH], axis=1, join="inner")
        pooled[s] = frame.mean(axis=1)
    # 43-trial deflation: 25 trials here (5 x 5 books) plus Study 1's 18
    s1 = json.loads((ct.OUT / "results.json").read_text())
    sr1 = [v["full_sharpe"] / math.sqrt(252) for bk in s1["books"].values() for v in bk["strategies"].values()]
    sr2 = [r.mean() / r.std() for bk in books.values() for k, r in bk.items() if k != "benchmark"]
    sr_all = np.array(sr1 + sr2)
    res = {"run": datetime.now(timezone.utc).isoformat(timespec="seconds"), "books": {}, "pooled_fresh": {}}
    for k, bk in books.items():
        res["books"][k] = {s: {"sharpe": ct.sharpe(r), "max_drawdown": ct.max_dd(r), "start": r.index[0].date().isoformat()}
                           for s, r in bk.items()}
    bm = pooled["benchmark"]
    for s in STRATS:
        lo, hi = ct.stationary_bootstrap_diff(pooled[s], bm, seed=7)
        crit = {
            "beats_benchmark_on_fresh": ct.sharpe(pooled[s]) > ct.sharpe(bm),
            "deflated_sharpe_ge_0.95": ct.deflated_sharpe(pooled[s], sr_all, N_TRIALS) >= 0.95,
            "bootstrap_ci_excludes_zero": lo > 0,
            "consistent_on_seen_HY_IG": all(res["books"][k][s]["sharpe"] > res["books"][k]["benchmark"]["sharpe"]
                                            for k in SEEN),
        }
        res["pooled_fresh"][s] = {"sharpe": ct.sharpe(pooled[s]), "benchmark_sharpe": ct.sharpe(bm),
                                  "deflated_sharpe": ct.deflated_sharpe(pooled[s], sr_all, N_TRIALS),
                                  "diff_ci95": [lo, hi], "max_drawdown": ct.max_dd(pooled[s]),
                                  "criteria": crit, "passes": all(crit.values())}
    res["pooled_fresh"]["benchmark"] = {"sharpe": ct.sharpe(bm), "max_drawdown": ct.max_dd(bm),
                                        "start": bm.index[0].date().isoformat()}
    passed = [s for s in STRATS if res["pooled_fresh"][s]["passes"]]
    res["verdict"] = f"passes: {', '.join(passed)}" if passed else "no strategy beats holding hedged credit"
    _chart(pooled)
    (ct.OUT / "results_study2.json").write_text(json.dumps(res, indent=1))
    return res


def _chart(pooled) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": "#e6e6e6", "font.size": 9.5, "figure.dpi": 140, "legend.frameon": False})
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    cols = {"benchmark": ("#666666", 2.0), "A_trend": ("#f47230", 1.3), "B_vol_managed": ("#257de0", 1.6),
            "C_turn_of_month": ("#00b894", 1.3), "D_equity_catch_up": ("#9b59b6", 1.3), "E_ensemble": ("#c0a000", 1.6)}
    for s, (c, lw) in cols.items():
        ax.plot((1 + pooled[s]).cumprod(), color=c, lw=lw, label=s.replace("_", " "))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:g}"))
    ax.set_title("Fresh books (ANGL, BKLN, EMB, equal weight): growth of $1 at 10% vol, net of costs")
    ax.legend(ncol=3, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(ct.ROOT / "charts" / "07_study2.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    r = study()
    print(json.dumps({"verdict": r["verdict"],
                      "pooled": {k: round(v["sharpe"], 3) for k, v in r["pooled_fresh"].items()}}, indent=1))
