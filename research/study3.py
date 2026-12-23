"""Study 3, exactly as pre-registered in PREREGISTRATION_3.md (literature sweep).

    python research/study3.py   -> research/results_study3.json, charts/08_study3.png
"""
from __future__ import annotations

import json
import math
from datetime import datetime, timezone

import credit_timing as ct
import numpy as np
import pandas as pd
import study2
from pandas.tseries.offsets import BDay, MonthEnd

SEEN = {"HYG": "IEI", "LQD": "IEF", "JNK": "IEI", "ANGL": "IEI", "BKLN": "SHY", "EMB": "IEF"}
FRESH = {"VCIT": "IEF", "VCSH": "SHY", "SJNK": "SHY", "FALN": "IEI", "SRLN": "SHY", "PCY": "IEF", "EMHY": "IEI"}
SIGNALS = [f"S{i:02d}" for i in range(1, 20)]
NAMES = {"S01": "TSMOM 1m", "S02": "TSMOM 3m", "S03": "equity momentum 3m", "S04": "SPY 200d trend",
         "S05": "VIX-managed", "S06": "VIX contango", "S07": "default spread", "S08": "term spread",
         "S09": "NFCI loosening", "S10": "low financial stress", "S11": "jobless claims momentum",
         "S12": "oil momentum", "S13": "weak dollar", "S14": "excess bond premium", "S15": "5d reversal",
         "S16": "Halloween", "S17": "equity catch-up 5d", "S18": "equity catch-up 60d", "S19": "ensemble"}
DAILY = {"S15", "S16", "S19"}
N_TRIALS = 81


def zmap(z: pd.Series) -> pd.Series:
    return (1 + z / 2).clip(0, 2)


def rz(s: pd.Series, w: int) -> pd.Series:
    return (s - s.rolling(w).mean()) / s.rolling(w).std()


def available(s: pd.Series, lag, idx: pd.DatetimeIndex) -> pd.Series:
    """Re-date a series to when it was public, then forward-fill onto trading days."""
    s = s.dropna()
    s.index = s.index + lag
    s = s[~s.index.duplicated(keep="last")]
    return s.reindex(s.index.union(idx)).ffill().reindex(idx)


def macro_multipliers(idx: pd.DatetimeIndex) -> pd.DataFrame:
    fred = pd.read_csv(ct.market_file("fred.csv"), parse_dates=["date"]).set_index("date")
    ex = pd.read_csv(ct.market_file("fred_extra.csv"), parse_dates=["date"]).set_index("date")
    etf = pd.read_csv(ct.market_file("etf_daily.csv"), parse_dates=["date"]).set_index("date")
    m = pd.DataFrame(index=idx)
    spy = etf["SPY_adj"].reindex(idx)
    r63 = spy.pct_change(63)
    m["S03"] = zmap(rz(r63, 252))
    m["S04"] = (spy > spy.rolling(200).mean()).astype(float).where(spy.rolling(200).count() == 200)
    vix = available(fred["vix"], BDay(1), idx)
    m["S05"] = (vix.expanding(252).median() / vix).clip(upper=2)
    vxv = available(ex["VXVCLS"], BDay(1), idx)
    m["S06"] = (vix / vxv < 1).astype(float).where(vxv.notna())
    dsp = available(fred["moodys_baa"] - fred["moodys_aaa"], BDay(1), idx)
    m["S07"] = zmap(rz(dsp, 756))
    m["S08"] = zmap(rz(available(ex["T10Y3M"], BDay(1), idx), 756))
    nfci = ex["NFCI"].dropna()
    m["S09"] = zmap(available(-rz(nfci.diff(4), 156), BDay(6), idx))
    m["S10"] = zmap(available(-rz(ex["STLFSI4"].dropna(), 156), BDay(6), idx))
    cl = ex["ICSA"].dropna()
    m["S11"] = zmap(available(-rz(cl.rolling(4).mean() / cl.rolling(26).mean() - 1, 156), BDay(6), idx))
    oil = available(ex["DCOILWTICO"], BDay(1), idx)
    m["S12"] = zmap(rz(oil.pct_change(63, fill_method=None), 252))
    usd = available(ex["DTWEXBGS"], BDay(6), idx)
    m["S13"] = zmap(-rz(usd.pct_change(63, fill_method=None), 252))
    ebp = pd.read_csv(ct.DATA / "ebp.csv", parse_dates=["date"]).set_index("date")["ebp"]
    ebp_z = rz(ebp, 60)
    ebp_z.index = ebp_z.index + MonthEnd(0)
    m["S14"] = zmap(available(ebp_z, BDay(30), idx))
    m["S16"] = pd.Series(idx.month.isin([11, 12, 1, 2, 3, 4]).astype(float), index=idx)
    return m


def book_multipliers(b: pd.DataFrame, spy_ret: pd.Series, macro: pd.DataFrame) -> pd.DataFrame:
    x = b["x"]
    m = macro.reindex(b.index).copy()
    m["S01"] = (x.rolling(21).sum() > 0).astype(float).where(x.rolling(21).count() == 21)
    m["S02"] = (x.rolling(63).sum() > 0).astype(float).where(x.rolling(63).count() == 63)
    m["S15"] = zmap(-rz(x.rolling(5).sum(), 252))
    r = spy_ret.reindex(b.index)
    beta = (x.rolling(252).cov(r) / r.rolling(252).var()).shift(1)
    resid = x - beta * r
    m["S17"] = zmap(-rz(resid.rolling(5).sum(), 252))
    m["S18"] = zmap(-rz(resid.rolling(60).sum(), 252))
    m["S19"] = m[SIGNALS[:18]].mean(axis=1, skipna=False)
    return m[SIGNALS]


def returns_for(df, credit, hedge, macro) -> dict[str, tuple[pd.Series, pd.Series]]:
    b = ct.book_frame(df, credit, hedge)
    mult = book_multipliers(b, df["SPY_adj"].pct_change(), macro)
    bench = study2.run(b, None, daily=False)
    out = {}
    for s in SIGNALS:
        start = mult[s].first_valid_index()
        if start is None:
            continue
        r = study2.run(b, mult[s], daily=s in DAILY)
        out[s] = (r[r.index >= start], bench[bench.index >= start])
    return out


def pool(books: dict, s: str) -> tuple[pd.Series, pd.Series]:
    strat = pd.concat([v[s][0] for v in books.values() if s in v], axis=1, join="inner").mean(axis=1)
    bench = pd.concat([v[s][1] for v in books.values() if s in v], axis=1, join="inner").mean(axis=1)
    return strat, bench


def study() -> dict:
    df = ct.load()
    macro = macro_multipliers(df.index)
    seen = {c: returns_for(df, c, h, macro) for c, h in SEEN.items()}
    fresh = {c: returns_for(df, c, h, macro) for c, h in FRESH.items()}
    s1 = json.loads((ct.OUT / "results.json").read_text())
    s2 = json.loads((ct.OUT / "results_study2.json").read_text())
    sr_prior = [v["full_sharpe"] / math.sqrt(252) for bk in s1["books"].values() for v in bk["strategies"].values()]
    sr_prior += [v["sharpe"] / math.sqrt(252) for bk in s2["books"].values() for k, v in bk.items() if k != "benchmark"]
    pools = {name: {s: pool(bks, s) for s in SIGNALS} for name, bks in (("seen", seen), ("fresh", fresh))}
    sr_here = [r.mean() / r.std() for p in pools.values() for (r, _) in p.values()]
    sr_all = np.array(sr_prior + sr_here)
    res = {"run": datetime.now(timezone.utc).isoformat(timespec="seconds"), "signals": {}}
    for s in SIGNALS:
        fr, fb = pools["fresh"][s]
        sr_, sb = pools["seen"][s]
        lo, hi = ct.stationary_bootstrap_diff(fr, fb, seed=11)
        dsr = ct.deflated_sharpe(fr, sr_all, N_TRIALS)
        crit = {"fresh_beats_benchmark": ct.sharpe(fr) > ct.sharpe(fb), "deflated_sharpe_ge_0.95": dsr >= 0.95,
                "bootstrap_ci_excludes_zero": lo > 0, "seen_beats_benchmark": ct.sharpe(sr_) > ct.sharpe(sb)}
        res["signals"][s] = {"name": NAMES[s], "fresh_sharpe": ct.sharpe(fr), "fresh_benchmark": ct.sharpe(fb),
                             "seen_sharpe": ct.sharpe(sr_), "seen_benchmark": ct.sharpe(sb),
                             "fresh_start": fr.index[0].date().isoformat(), "deflated_sharpe": dsr,
                             "diff_ci95": [lo, hi], "fresh_max_dd": ct.max_dd(fr), "bench_max_dd": ct.max_dd(fb),
                             "criteria": crit, "passes": all(crit.values())}
    passed = [f"{s} {NAMES[s]}" for s in SIGNALS if res["signals"][s]["passes"]]
    res["verdict"] = ("passes: " + "; ".join(passed)) if passed else "no signal passes"
    _chart(res)
    (ct.OUT / "results_study3.json").write_text(json.dumps(res, indent=1))
    return res


def _chart(res) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": "#e6e6e6", "font.size": 9, "figure.dpi": 140})
    sig = res["signals"]
    order = sorted(sig, key=lambda s: sig[s]["fresh_sharpe"] - sig[s]["fresh_benchmark"])
    d = [sig[s]["fresh_sharpe"] - sig[s]["fresh_benchmark"] for s in order]
    lo = [sig[s]["diff_ci95"][0] for s in order]
    hi = [sig[s]["diff_ci95"][1] for s in order]
    fig, ax = plt.subplots(figsize=(7.5, 5.6))
    y = np.arange(len(order))
    ax.hlines(y, lo, hi, color="#bbbbbb", lw=2)
    ax.plot(d, y, "o", color="#257de0")
    ax.axvline(0, color="#666666", lw=1)
    ax.set_yticks(y, [f"{s} {sig[s]['name']}" for s in order])
    ax.set_xlabel("Sharpe minus always-long benchmark, fresh ETFs (95% bootstrap CI)")
    ax.set_title("Study 3: 19 literature signals vs holding hedged credit")
    fig.tight_layout()
    fig.savefig(ct.ROOT / "charts" / "08_study3.png", bbox_inches="tight")
    plt.close(fig)


def diagnostics() -> dict:
    """Post-hoc checks (NOT part of the pass criteria): how much of each edge is March 2020?"""
    df = ct.load()
    macro = macro_multipliers(df.index)
    fresh = {c: returns_for(df, c, h, macro) for c, h in FRESH.items()}
    covid = lambda r: r[~((r.index >= "2020-02-15") & (r.index <= "2020-05-31"))]  # noqa: E731
    out = {}
    for s in SIGNALS:
        fr, fb = pool(fresh, s)
        out[s] = {"name": NAMES[s], "fresh_ex_covid": ct.sharpe(covid(fr)), "bench_ex_covid": ct.sharpe(covid(fb))}
    for c, h in (("HYG", "IEI"), ("LQD", "IEF")):
        R = returns_for(df, c, h, macro)
        for s in ("S01", "S03", "S09", "S14"):
            r, b = R[s]
            post = lambda x: x[x.index >= "2010-01-01"]  # noqa: E731
            out[s][f"{c}_2010plus"] = [ct.sharpe(post(r)), ct.sharpe(post(b))]
    (ct.OUT / "results_study3_diagnostics.json").write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    import sys
    if "--diagnostics" in sys.argv:
        print(json.dumps(diagnostics(), indent=1))
        raise SystemExit
    r = study()
    print(r["verdict"])
    for s, v in r["signals"].items():
        print(f"{s} {v['name']:24s} fresh {v['fresh_sharpe']:+.2f} vs {v['fresh_benchmark']:+.2f}  "
              f"seen {v['seen_sharpe']:+.2f} vs {v['seen_benchmark']:+.2f}  dsr {v['deflated_sharpe']:.2f}  "
              f"ci [{v['diff_ci95'][0]:+.2f},{v['diff_ci95'][1]:+.2f}]")
