"""What the public tape says about how CDX actually trades.

    python research/cdx_microstructure.py -> research/results_microstructure.json,
                                            charts/12_cdx_microstructure.png, charts/13_cdx_vols.png

From data/cdx_trades (every reported CDX IG/HY index trade) and
data/cdx_option_vols.csv (implied vols from real option trades):

* liquidity: daily volume, trade-size distribution, the share of block and
  capped (very large) trades, and when in the New York day trading happens;
* the index roll: every March and September a new series becomes on-the-run.
  For each roll in the data: how fast volume migrates from the old series to
  the new one, and the roll spread (new minus old, same day);
* options: at-the-money implied vol through time and the skew (vol against
  moneyness) on the latest days.

Descriptive only. Days come from DTCC's cumulative reports, so a trade
reported late is counted on its report day; trades are flagged when their
execution date differs and the timing statistics use same-day trades only.
"""
from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]


def load_trades() -> pd.DataFrame:
    files = sorted((ROOT / "data" / "cdx_trades").glob("*.csv.gz"))
    if not files:
        return pd.DataFrame()
    t = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    t["ts"] = pd.to_datetime(t["ts"], utc=True)
    t["level"] = t["spread_bp"].fillna(t["price"])
    return t


def on_the_run(t: pd.DataFrame) -> pd.Series:
    """Most-traded 5y maturity per index and report date."""
    g = t.groupby(["index", "date", "maturity"])["notional"].sum().reset_index()
    idx = g.groupby(["index", "date"])["notional"].idxmax()
    return g.loc[idx].set_index(["index", "date"])["maturity"]


def liquidity(t: pd.DataFrame, otr: pd.Series) -> dict:
    out = {}
    t = t.join(otr.rename("otr"), on=["index", "date"])
    o = t[t["maturity"] == t["otr"]]
    for name, x in o.groupby("index"):
        daily = x.groupby("date").agg(trades=("notional", "size"), notional=("notional", "sum"))
        sd = x[x["same_day"]]
        ny_hour = sd["ts"].dt.tz_convert("America/New_York").dt.hour
        out[name] = {
            "days": int(len(daily)),
            "median_daily_trades": float(daily["trades"].median()),
            "median_daily_notional_bn": round(float(daily["notional"].median()) / 1e9, 2),
            "trade_size_mm": {q: round(float(x["notional"].quantile(p)) / 1e6, 1)
                              for q, p in (("p10", 0.1), ("median", 0.5), ("p90", 0.9))},
            "share_capped_trades": round(float(x["capped"].mean()), 3),
            "share_block_trades": round(float(x["block"].mean()), 3),
            "share_notional_8am_12pm_NY": round(float(sd.loc[ny_hour.between(8, 11), "notional"].sum() / sd["notional"].sum()), 3)
            if len(sd) else None,
            "volume_by_NY_hour_pct": {int(h): round(float(v), 1) for h, v in
                                      (sd.groupby(ny_hour)["notional"].sum() / sd["notional"].sum() * 100).items()}
            if len(sd) else {},
        }
    return out


def rolls(t: pd.DataFrame, otr: pd.Series) -> list[dict]:
    """Each change of on-the-run maturity is a roll: volume migration and roll spread."""
    res = []
    for name in otr.index.get_level_values(0).unique():
        s = otr.loc[name].sort_index()
        changes = s[s != s.shift()].index[1:]
        for d in changes:
            new, old = s.loc[d], s.shift().loc[d]
            if pd.Timestamp(new) <= pd.Timestamp(old):     # a maturity going backwards is noise, not a roll
                continue
            win = sorted(t.loc[t["index"] == name, "date"].unique())
            i = win.index(d)
            days = win[max(0, i - 5): i + 15]
            rows = []
            for day in days:
                x = t[(t["index"] == name) & (t["date"] == day)]
                n_new = x.loc[x["maturity"] == new, "notional"].sum()
                n_old = x.loc[x["maturity"] == old, "notional"].sum()
                lv = {}
                for m in (new, old):
                    y = x[x["maturity"] == m]
                    lv[m] = float(np.average(y["level"], weights=y["notional"])) if len(y) else np.nan
                rows.append({"date": day, "share_new": round(float(n_new / (n_new + n_old)), 3) if n_new + n_old else None,
                             "roll_spread": round(lv[new] - lv[old], 3) if np.isfinite(lv[new] - lv[old]) else None})
            first80 = next((r["date"] for r in rows if r["share_new"] is not None and r["share_new"] >= 0.8), None)
            rs = [r["roll_spread"] for r in rows if r["roll_spread"] is not None and r["date"] >= d]
            res.append({"index": name, "roll_date": d, "old_maturity": old, "new_maturity": new,
                        "unit": "bp" if name.endswith("IG") else "price points",
                        "first_day_new_series_80pct_of_volume": first80,
                        "median_roll_spread_after_roll": round(float(np.median(rs)), 3) if rs else None,
                        "days": rows})
    return res


def option_summary() -> dict:
    p = ROOT / "data" / "cdx_option_vols.csv"
    if not p.exists():
        return {}
    v = pd.read_csv(p)
    out = {"trades_with_implied_vol": int(len(v)), "days": int(v["date"].nunique())}
    for name, x in v.groupby("index"):
        atm = x[x["moneyness"].between(0.95, 1.05) & (x["T_years"] < 0.35)]
        ts = atm.groupby("date")["vol"].median()
        xs = x[x["T_years"] < 0.35]
        slope = float(np.polyfit(xs["moneyness"], xs["vol"], 1)[0]) if len(xs) >= 5 and xs["moneyness"].std() > 0 else None
        out[name] = {"atm_vol_median": round(float(ts.median()), 3) if len(ts) else None,
                     "atm_vol_latest": round(float(ts.iloc[-1]), 3) if len(ts) else None,
                     # middle 80% of daily medians: thin days and the odd mis-keyed premium make the extremes noise
                     "atm_vol_range": [round(float(ts.quantile(0.1)), 3), round(float(ts.quantile(0.9)), 3)] if len(ts) else None,
                     "atm_vol_days": int(len(ts)),
                     "skew_vol_per_unit_moneyness": round(slope, 3) if slope is not None else None,
                     "share_payers": round(float((x["type"] == "payer").mean()), 3)}
    return out


def charts(t: pd.DataFrame, otr: pd.Series, liq: dict, rl: list[dict]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    blue, orange, grey = "#1f3b73", "#d9822b", "#888888"
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
    tt = t.join(otr.rename("otr"), on=["index", "date"])
    o = tt[tt["maturity"] == tt["otr"]]
    for name, c in (("CDX.NA.IG", blue), ("CDX.NA.HY", orange)):
        d = o[o["index"] == name].groupby("date")["notional"].sum() / 1e9
        ax[0].plot(pd.to_datetime(d.index), d.values, color=c, lw=1.2, label=name.replace("CDX.NA.", "CDX "))
        h = liq.get(name, {}).get("volume_by_NY_hour_pct", {})
        if h:
            hrs = sorted(h)
            ax[1].bar([x + (0.2 if name.endswith("HY") else -0.2) for x in hrs], [h[x] for x in hrs], width=0.4,
                      color=c, label=name.replace("CDX.NA.", "CDX "))
    ax[0].set_title("On-the-run daily notional ($bn, reported)", fontsize=10, loc="left")
    ax[0].legend(frameon=False, fontsize=8)
    ax[1].set_title("Share of volume by New York hour (%)", fontsize=10, loc="left")
    ax[1].set_xlabel("Hour (ET)")
    ax[1].set_xlim(6, 18)
    ax[1].legend(frameon=False, fontsize=8)
    for r in rl:
        d = [x for x in r["days"] if x["share_new"] is not None]
        if not d:
            continue
        k = [x["date"] for x in d].index(r["roll_date"]) if r["roll_date"] in [x["date"] for x in d] else 0
        ax[2].plot(np.arange(len(d)) - k, [x["share_new"] * 100 for x in d],
                   color=blue if r["index"].endswith("IG") else orange, marker="o", ms=3,
                   ls="--" if r["roll_date"][5:7] in ("03", "04") else "-",
                   label=f"{r['index'].replace('CDX.NA.', 'CDX ')} {r['roll_date'][:7]} roll")
    ax[2].axvline(0, color=grey, lw=0.8)
    ax[2].set_title("Roll: new series' share of volume (%)", fontsize=10, loc="left")
    ax[2].set_xlabel("Trading days from roll")
    ax[2].legend(frameon=False, fontsize=7)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
        a.grid(axis="y", color="0.92", lw=0.6)
    fig.tight_layout()
    fig.savefig(ROOT / "charts/12_cdx_microstructure.png", dpi=150)
    plt.close(fig)

    p = ROOT / "data" / "cdx_option_vols.csv"
    if p.exists():
        v = pd.read_csv(p)
        fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
        for name, c in (("CDX.NA.IG", blue), ("CDX.NA.HY", orange)):
            x = v[(v["index"] == name)]
            atm = x[x["moneyness"].between(0.95, 1.05) & (x["T_years"] < 0.35)].groupby("date")["vol"].median()
            ax[0].scatter(pd.to_datetime(atm.index), atm.values * 100, color=c, s=5, alpha=0.25)
            sm = atm.rolling(10, min_periods=4).median()
            ax[0].plot(pd.to_datetime(sm.index), sm.values * 100, color=c, lw=1.6,
                       label=name.replace("CDX.NA.", "CDX ") + " (10-day median)")
            last = x[x["date"] >= sorted(x["date"].unique())[-min(10, x["date"].nunique())]] if len(x) else x
            last = last[(last["T_years"] < 0.35) & last["vol"].between(0.05, 1.5)]
            ax[1].scatter(last["moneyness"], last["vol"] * 100, s=np.clip(last["notional_mm"] / 10, 6, 60), color=c,
                          alpha=0.6, label=name.replace("CDX.NA.", "CDX ") + " (last 10 days, <4m expiry)")
        ax[0].set_ylim(0, 100)
        ax[0].set_title("At-the-money implied vol from real option trades (%)", fontsize=10, loc="left")
        ax[1].set_title("Skew: implied vol vs strike / forward (bubble = notional)", fontsize=10, loc="left")
        ax[1].set_xlabel("Strike / underlying spread")
        for a in ax:
            a.legend(frameon=False, fontsize=8)
            a.spines[["top", "right"]].set_visible(False)
            a.grid(axis="y", color="0.92", lw=0.6)
        fig.tight_layout()
        fig.savefig(ROOT / "charts/13_cdx_vols.png", dpi=150)
        plt.close(fig)


def main() -> dict:
    t = load_trades()
    if t.empty:
        return {}
    otr = on_the_run(t)
    liq = liquidity(t, otr)
    rl = rolls(t, otr)
    res = {"period": [t["date"].min(), t["date"].max()], "report_days": int(t["date"].nunique()),
           "trades": int(len(t)), "liquidity": liq,
           "rolls": [{k: v for k, v in r.items() if k != "days"} for r in rl],
           "roll_paths": rl, "options": option_summary()}
    (ROOT / "research" / "results_microstructure.json").write_text(json.dumps(res, indent=1, default=str))
    charts(t, otr, liq, rl)
    return res


if __name__ == "__main__":
    r = main()
    print(json.dumps({k: v for k, v in r.items() if k != "roll_paths"}, indent=1, default=str))
