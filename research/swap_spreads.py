"""US SOFR swap spreads from the public tape.

    python research/swap_spreads.py -> data/swap_spreads.csv,
                                       research/results_swap_spreads.json,
                                       charts/15_swap_spreads.png

Swap spread = SOFR OIS par swap rate - Treasury par (constant-maturity) yield
at the same tenor, quoted the way the market quotes it: the two rates
subtracted as they stand (the swap fixed leg is annual ACT/360, the Treasury
yield semi-annual; desks do not convert, and nor does this).

The swap rate each day is the median fixed rate of spot-starting USD SOFR OIS
swaps reported to DTCC at that tenor (data/sofr_curve.csv, the same rates
the engine bootstraps its discount curve from). Days with fewer than
MIN_TRADES reported swaps at a tenor are dropped, so a thin tape cannot make
a spread. Treasury yields are FRED's H.15 constant-maturity series.

Negative spreads (swaps below Treasuries) are the post-2008 norm: banks'
balance-sheet cost of holding Treasuries and heavy Treasury supply. The
spread is the price relative-value funds trade when they buy Treasuries and
pay fixed on swaps (the "swap spread trade").
"""
from __future__ import annotations

import json
import pathlib

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
TENORS = {2: "ust_2y", 5: "ust_5y", 10: "ust_10y", 30: "ust_30y"}
MIN_TRADES = 5


def swap_spreads() -> pd.DataFrame:
    s = pd.read_csv(ROOT / "data" / "sofr_curve.csv")
    f = pd.read_csv(ROOT / "data" / "fred.csv").set_index("date")
    rows = []
    for y, col in TENORS.items():
        x = s[(s["tenor_m"] == 12 * y) & (s["trades"] >= MIN_TRADES)].set_index("date")
        ust = f[col].reindex(x.index)
        sp = (x["rate"] * 100 - ust) * 100          # bp
        rows.append(pd.DataFrame({"date": x.index.values, "tenor_y": y, "swap_pct": (x["rate"] * 100).round(4),
                                  "ust_pct": ust.values, "spread_bp": sp.round(2).values,
                                  "trades": x["trades"].values}, index=range(len(x))))
    out = pd.concat(rows).dropna(subset=["spread_bp"]).sort_values(["date", "tenor_y"])
    return out


def main() -> None:
    d = swap_spreads()
    d.to_csv(ROOT / "data" / "swap_spreads.csv", index=False)
    w = d.pivot(index="date", columns="tenor_y", values="spread_bp")
    last = w.dropna(how="all").index.max()
    res = {"period": [str(w.index.min()), str(last)], "days": int(len(w)), "min_trades": MIN_TRADES,
           "latest": {f"{t}y": (None if pd.isna(w.loc[last, t]) else float(w.loc[last, t])) for t in w.columns},
           "median_bp": {f"{t}y": round(float(w[t].median()), 1) for t in w.columns},
           "range_bp": {f"{t}y": [round(float(w[t].min()), 1), round(float(w[t].max()), 1)] for t in w.columns},
           "daily_change_sd_bp": {f"{t}y": round(float(w[t].diff().std()), 2) for t in w.columns}}
    (ROOT / "research" / "results_swap_spreads.json").write_text(json.dumps(res, indent=1))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 3.8))
    idx = pd.to_datetime(w.index)
    for t, c in zip((2, 5, 10, 30), ("#9bbcf2", "#5a8fe0", "#2563c9", "#163d7a")):
        if t in w:
            ax.plot(idx, w[t].rolling(5, min_periods=3).median(), color=c, lw=1.8, label=f"{t}y")
    ax.axhline(0, color="#888", lw=0.8)
    ax.set_ylabel("SOFR swap - Treasury (bp)")
    ax.set_title("US SOFR swap spreads from DTCC-reported swaps (5-day median)")
    ax.legend(ncol=4, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(ROOT / "charts" / "15_swap_spreads.png", dpi=130)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
