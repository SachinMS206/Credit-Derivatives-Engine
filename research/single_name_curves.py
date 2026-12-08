"""Real single-name CDS curves from the SEC-reported trade tape.

    python research/single_name_curves.py -> research/results_single_name.json, charts/14_single_name_curves.png

The public tape (data/sn_trades, from DTCC's SEC credit report) names the
reference entity, the maturity and the standard coupon of each single-name
CDS trade. A minority report the quoted spread; most report only the unsigned
cash paid at settlement. For a cash-only trade there are two candidate
spreads (protection buyer paid the cash, or received it); the candidate
closer to the entity's quoted-spread trades within +-10 report days is kept,
and the trade is dropped if no quoted trade is close enough to decide.

For the most-traded entities this gives:
* a 5y spread history (trades maturing 4.5-5.5y out, daily median);
* a current term structure (last 20 report days, median by tenor bucket),
  bootstrapped into an ISDA hazard curve where there are 3+ tenors, with the
  implied 5y default probability.

Discounting uses the SOFR curve from the same day's reported swaps where
available (pipeline/dtcc.py), else Treasuries. Recovery 40% (senior), the
ISDA standard. Descriptive: one trade can move a thin name's level.
"""
from __future__ import annotations

import json
import pathlib
import sys
from datetime import date

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pipeline"))
from creditengine import cds as C  # noqa: E402

BUCKETS = [1, 2, 3, 4, 5, 7, 10]
TOP_N = 25
MIN_TRADES = 100   # below this a name's curve is too thin to report
REC = 0.4


def load() -> pd.DataFrame:
    files = sorted((ROOT / "data" / "sn_trades").glob("*.csv.gz"))
    if not files:
        return pd.DataFrame()
    t = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    t["years"] = (pd.to_datetime(t["maturity"]) - pd.to_datetime(t["date"])).dt.days / 365.25
    return t[t["years"].between(0.5, 11)]


def candidates(td: date, mat: date, coupon: float, cash: float, acc: float, yc) -> tuple[float, float]:
    """Quoted spreads (bp) if the protection buyer paid / received the reported cash."""
    out = []
    for up in (cash + acc, -cash + acc):
        try:
            out.append(C.upfront_to_quoted_spread(td, mat, up, coupon, yc, REC) * 1e4)
        except Exception:  # noqa: BLE001  (an upfront no spread can reach)
            out.append(np.nan)
    return out[0], out[1]


CACHE = ROOT / "data" / "sn_candidates.csv.gz"
KEY = ["date", "ts", "entity", "maturity", "coupon_bp", "cash_frac"]
ANCHOR_YEARS = 1.5      # anchors must be on the same part of the curve
ANCHOR_DAYS = 10        # ... and within this many report days


def _candidates_cached(t: pd.DataFrame, curve_for, cache: pathlib.Path | None) -> pd.DataFrame:
    """Both candidate spreads (buyer paid / received the cash) for every cash-only trade.

    Solving them is the expensive part (two ISDA inversions per trade), so they
    are cached by trade key; the resolution rule below is cheap and can change
    without recomputing anything.
    """
    cash = t[t["spread_bp"].isna() & t["cash_frac"].notna()].copy()
    for k in KEY:
        cash[k] = cash[k].astype(str)
    done = pd.read_csv(cache, dtype={k: str for k in KEY}) if cache is not None and cache.exists() else pd.DataFrame(columns=KEY + ["s_pay", "s_rec"])
    m = cash.merge(done, on=KEY, how="left")
    todo = m[m["s_pay"].isna() & m["s_rec"].isna() & ~m.set_index(KEY).index.isin(done.set_index(KEY).index)]
    curves: dict = {}
    new = []
    for _, r in todo.iterrows():
        td, mat = date.fromisoformat(r["date"]), date.fromisoformat(r["maturity"])
        if r["date"] not in curves:
            curves[r["date"]] = curve_for(td)
        cpn = float(r["coupon_bp"]) / 1e4
        acc = cpn * C.CDS(td, mat, cpn, REC).accrued_days() / 360
        s1, s2 = candidates(td, mat, cpn, float(r["cash_frac"]), acc, curves[r["date"]])
        new.append({**{k: r[k] for k in KEY}, "s_pay": s1, "s_rec": s2})
    allc = pd.concat([done, pd.DataFrame(new)], ignore_index=True) if new else done
    allc = allc.drop_duplicates(subset=KEY)          # identical trades share a key and their candidates
    if cache is not None and new:
        allc.to_csv(cache, index=False, compression="gzip")
    out = cash.drop(columns=[c for c in ("s_pay", "s_rec") if c in cash]).merge(allc, on=KEY, how="left")
    out.index = cash.index
    return out


def resolve(t: pd.DataFrame, curve_for, cache: pathlib.Path | None = None) -> pd.DataFrame:
    """Give every usable trade a quoted spread.

    * reported spread: used as is;
    * cash only, one candidate economically possible (the other is negative or
      unreachable): that candidate;
    * cash only, both possible: the candidate nearer (in log terms) to the
      median of anchor prints on the same entity, within ANCHOR_YEARS of
      maturity and ANCHOR_DAYS report days, and only if it is clearly nearer
      (the other is at least twice as far); otherwise the trade is dropped.
      Anchors are reported spreads and unambiguous cash trades.
    """
    t = t.copy()
    t["spread"] = t["spread_bp"]
    t["source"] = np.where(t["spread_bp"].notna(), "quoted", None)
    c = _candidates_cached(t, curve_for, cache)
    valid = lambda x: np.isfinite(x) and x > 0  # noqa: E731
    for i, r in c.iterrows():
        cs = [x for x in (r["s_pay"], r["s_rec"]) if valid(x)]
        if len(cs) == 1:
            t.at[i, "spread"], t.at[i, "source"] = cs[0], "cash, unambiguous"
    dates = sorted(t["date"].unique())
    pos = {d: k for k, d in enumerate(dates)}
    t["_k"] = t["date"].map(pos)
    for i, r in c.iterrows():
        if pd.notna(t.at[i, "spread"]):
            continue
        cs = [x for x in (r["s_pay"], r["s_rec"]) if valid(x)]
        if len(cs) != 2:
            continue
        g = t[(t["entity"] == t.at[i, "entity"]) & t["spread"].notna()]
        near = g[((g["_k"] - t.at[i, "_k"]).abs() <= ANCHOR_DAYS) & ((g["years"] - t.at[i, "years"]).abs() <= ANCHOR_YEARS)]
        if near.empty:
            continue
        anchor = near["spread"].median()
        d = sorted((abs(np.log(x / anchor)), x) for x in cs)
        if d[0][0] * 2 < d[1][0]:
            t.at[i, "spread"], t.at[i, "source"] = d[0][1], "cash, resolved"
    return t[t["spread"].notna()].drop(columns=["_k"])


def robust(r: pd.DataFrame) -> pd.DataFrame:
    """Drop prints far from the entity's local level (mis-keyed quotes): more than
    3 robust standard deviations (in log spread) from the median of the
    surrounding +-5 report days, within the same tenor bucket."""
    r = r.copy()
    r["b"] = r["years"].map(bucket)
    r["ls"] = np.log(r["spread"])
    dates = sorted(r["date"].unique())
    pos = {d: i for i, d in enumerate(dates)}
    r["k"] = r["date"].map(pos)
    keep = np.ones(len(r), bool)
    for (_, _), g in r.groupby(["entity", "b"]):
        if len(g) < 5:
            continue
        for idx, row in g.iterrows():
            w = g[(g["k"] - row["k"]).abs() <= 5]["ls"]
            if len(w) < 4:
                continue
            med = w.median()
            mad = max(1.4826 * (w - med).abs().median(), 0.05)
            if abs(row["ls"] - med) > 3 * mad:
                keep[r.index.get_loc(idx)] = False
    return r[keep].drop(columns=["ls", "k"])


def bucket(y: float) -> int:
    return min(BUCKETS, key=lambda b: abs(b - y))


def analyse(t: pd.DataFrame, curve_for) -> dict:
    top = t["entity"].value_counts().head(TOP_N).index
    r = robust(resolve(t[t["entity"].isin(top)], curve_for, CACHE))
    last_dates = sorted(r["date"].unique())[-20:]
    out = {"entities": {}, "trades_used": int(len(r)),
           "share_resolved_from_cash": round(float((r["source"] == "cash, resolved").mean()), 3) if len(r) else 0.0}
    for ent, g in r.groupby("entity"):
        five = g[g["years"].between(4.5, 5.5)].groupby("date")["spread"].median()
        recent = g[g["date"].isin(last_dates)].assign(b=lambda x: x["years"].map(bucket))
        ts = recent.groupby("b")["spread"].agg(["median", "count"])
        e = {"sector": g["sector"].iloc[0], "names_seen": sorted(g["name_raw"].astype(str).unique())[:3],
             "trades": int(len(g)), "days_with_5y": int(len(five)),
             "spread_5y_latest_bp": round(float(five.iloc[-5:].median()), 1) if len(five) else None,
             "latest_5y_date": five.index[-1] if len(five) else None,
             "spread_5y_range_bp": [round(float(five.quantile(0.1)), 1), round(float(five.quantile(0.9)), 1)] if len(five) >= 5 else None,
             "term_structure_bp": {int(b): round(float(v), 1) for b, v in ts["median"].items()},
             "term_structure_trades": {int(b): int(v) for b, v in ts["count"].items()}}
        # do quoted and cash-implied prints agree? (they should, up to bid/offer and timing)
        rec5 = g[g["date"].isin(last_dates) & g["years"].between(3, 7)]
        qm = rec5.loc[rec5["source"] == "quoted", "spread"].median()
        cm = rec5.loc[rec5["source"] != "quoted", "spread"].median()
        if np.isfinite(qm) and np.isfinite(cm):
            e["quoted_vs_cash_ratio"] = round(float(qm / cm), 2)
            e["consistent"] = bool(abs(np.log(qm / cm)) < np.log(1.25))
        if len(ts) >= 3 and e.get("consistent", True):
            td = date.fromisoformat(last_dates[-1])
            yc = curve_for(td)
            from creditengine import dates as D
            mats = [D.standard_maturity(td, int(b)) for b in ts.index]
            try:
                hc = C.bootstrap_hazard_curve(td, mats, list(ts["median"] / 1e4), yc, REC)
                e["default_prob_5y"] = round(1 - hc.survival(D.standard_maturity(td, 5)), 4)
                e["hazards"] = [round(float(h), 5) for h in hc.hazards()]
            except Exception as ex:  # noqa: BLE001  (an inverted, non-bootstrappable curve)
                e["bootstrap_error"] = str(ex)[:80]
        e["enough_data"] = bool(len(g) >= MIN_TRADES)
        out["entities"][ent] = e
        out.setdefault("_five_series", {})[ent] = {d: round(float(v), 2) for d, v in five.items()}
    return out


def chart(res: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ents = sorted(((k, v) for k, v in res["entities"].items()
                   if len(v["term_structure_bp"]) >= 3 and v.get("consistent", True) and v["trades"] >= MIN_TRADES),
                  key=lambda kv: -kv[1]["trades"])[:8]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
    cmap = plt.get_cmap("tab10")
    for i, (k, v) in enumerate(ents):
        ts = v["term_structure_bp"]
        ax[0].plot(list(ts), list(ts.values()), marker="o", color=cmap(i), lw=1.6, label=k.title()[:28])
    ax[0].set_yscale("log")
    ax[0].set_xlabel("Tenor (years)")
    ax[0].set_title("Single-name CDS curves from real trades (last 20 days, median, bp)", fontsize=10, loc="left")
    ax[0].legend(frameon=False, fontsize=7.5)
    five = res.get("_five_series", {})
    for i, (k, _) in enumerate(ents[:5]):
        s = pd.Series(five.get(k, {}))
        if len(s) < 5:
            continue
        s.index = pd.to_datetime(s.index)
        sm = s.rolling(5, min_periods=2).median()
        ax[1].plot(sm.index, sm.values, color=cmap(i), lw=1.4, label=k.title()[:28])
    ax[1].set_yscale("log")
    ax[1].set_title("5y spread from real trades (5-day median, bp)", fontsize=10, loc="left")
    ax[1].legend(frameon=False, fontsize=7.5)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
        a.grid(axis="y", color="0.92", lw=0.6, which="both")
    fig.tight_layout()
    fig.savefig(ROOT / "charts/14_single_name_curves.png", dpi=150)
    plt.close(fig)


def main() -> dict:
    import dtcc
    t = load()
    if t.empty:
        return {}
    res = analyse(t, dtcc.curve_for)
    res["period"] = [t["date"].min(), t["date"].max()]
    (ROOT / "research" / "results_single_name.json").write_text(json.dumps(res, indent=1, default=str))
    chart(res)
    return res


if __name__ == "__main__":
    r = main()
    print(json.dumps({k: v for k, v in r.items() if k != "_five_series"}, indent=1, default=str)[:4000])
