"""Equity-implied credit: does the stock market price corporate credit the
same way the bond market does?

Design (fixed before the first run, and reported whatever the result):

* Credit: the Gilchrist-Zakrajsek (GZ) corporate bond spread, monthly, the
  longest clean public credit-spread history (data/ebp.csv).
* Equity: S&P 500 (SPY, total return) as the "share price" of a
  representative US issuer, and VIX as its equity volatility.
* Model: CreditGrades, 5-year spread, flat rate = 5y Treasury, recovery 40%,
  published L_bar = 0.5 and lambda = 0.3. Two parameters are fitted:
  a debt ratio d, with debt per share D_t = d x (60-month average of the
  index), so leverage rises when equity falls below its trend; and a
  multiplier k on VIX (single-issuer equity is more volatile than the index).
* Fit on 2003-2014 by least squares on log spreads; then frozen and evaluated
  out of sample on 2015 to the latest month: level correlation, correlation
  of monthly changes, RMSE, and the latest gap (market - model) as a z-score
  of the out-of-sample residual.

Version history, kept so the change is visible: the first run (v1) held
debt per share fixed for 23 years. As the index roughly quadrupled, model
leverage drifted from ~50% to 17% and the model spread fell to 3bp against a
100bp market spread (out-of-sample level correlation 0.66, monthly-change
correlation 0.88, RMSE 130bp). That is a design error (company debt grows with
the economy), not a finding, so v2 ties debt to the equity trend. Nothing else
changed between v1 and v2.

This is an index-level illustration of the capital-structure approach, not
a single-name trade: SPY is not the equity of the bond issuers, and GZ is a
bond spread, not CDS. It is descriptive: no trading rule is tested.

    python research/equity_credit.py  -> research/results_equity_credit.json, charts/10_equity_credit.png
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from creditengine.structural import CreditGrades  # noqa: E402

FIT_END = "2014-12-31"
OOS_START = "2015-01-01"


def load() -> pd.DataFrame:
    fred = pd.read_csv(ROOT / "data/private/fred.csv", parse_dates=["date"]).set_index("date")
    etf = pd.read_csv(ROOT / "data/private/etf_daily.csv", parse_dates=["date"]).set_index("date")
    gz = pd.read_csv(ROOT / "data/ebp.csv", parse_dates=["date"]).set_index("date")
    # month-end equity and vol; GZ is a monthly average, so average VIX over the month too
    m = pd.DataFrame({
        "spy": etf["SPY_adj"].resample("ME").last(),
        "vix": fred["vix"].resample("ME").mean(),
        "r5": fred["ust_5y"].resample("ME").mean() / 100,
    })
    gzm = gz["gz_spread"].copy()
    gzm.index = gzm.index + pd.offsets.MonthEnd(0)
    m["gz"] = gzm / 100
    m = m.dropna()
    m = m[m.index >= "2003-01-01"]
    m["S"] = m["spy"] / m["spy"].iloc[0]
    # trailing 60-month average, computed from the full SPY history (starts 2002)
    spy_m = etf["SPY_adj"].resample("ME").last().dropna()
    m["trend"] = (spy_m.rolling(60, min_periods=12).mean() / m["spy"].iloc[0]).reindex(m.index)
    return m.dropna()


def model_spreads(m: pd.DataFrame, d: float, k: float) -> np.ndarray:
    out = np.empty(len(m))
    for i, (S, tr, vix, r) in enumerate(zip(m["S"], m["trend"], m["vix"], m["r5"])):
        out[i] = CreditGrades(S, k * vix / 100, d * tr).spread(5.0, max(r, 1e-4), 0.4)
    return out


def main() -> dict:
    m = load()
    ins = m[m.index <= FIT_END]

    def loss(x):
        D, k = np.exp(x)
        s = model_spreads(ins, D, k)
        if not np.all(np.isfinite(s)) or np.any(s <= 0):
            return 1e6
        return float(np.mean((np.log(s) - np.log(ins["gz"])) ** 2))

    best = None
    for D0 in (0.5, 1.0, 2.0):
        for k0 in (1.0, 1.5, 2.0):
            r = minimize(loss, np.log([D0, k0]), method="Nelder-Mead",
                         options={"xatol": 1e-8, "fatol": 1e-12, "maxiter": 4000})
            if best is None or r.fun < best.fun:
                best = r
    D, k = map(float, np.exp(best.x))
    m["model"] = model_spreads(m, D, k)
    m["gap"] = m["gz"] - m["model"]
    oos = m[m.index >= OOS_START]
    fit = m[m.index <= FIT_END]

    def stats(df):
        return {
            "months": int(len(df)),
            "corr_levels": float(np.corrcoef(df["gz"], df["model"])[0, 1]),
            "corr_monthly_changes": float(np.corrcoef(df["gz"].diff().dropna(), df["model"].diff().dropna())[0, 1]),
            "rmse_bp": float(np.sqrt(np.mean((df["gz"] - df["model"]) ** 2)) * 1e4),
            "mean_gap_bp": float(df["gap"].mean() * 1e4),
        }

    z = (oos["gap"].iloc[-1] - oos["gap"].mean()) / oos["gap"].std()
    last = m.iloc[-1]
    res = {
        "design": "CreditGrades on SPY + VIX vs GZ corporate bond spread; fit 2003-2014, frozen, evaluated 2015-",
        "version": 2,
        "params": {"debt_ratio_to_trend": D, "vix_multiplier": k, "L_bar": 0.5, "lambda": 0.3, "recovery": 0.4,
                   "tenor_years": 5, "fit_loss_mse_log": float(best.fun)},
        "in_sample": stats(fit),
        "out_of_sample": stats(oos),
        "latest": {"month": str(m.index[-1].date()), "gz_bp": float(last["gz"] * 1e4),
                   "model_bp": float(last["model"] * 1e4), "gap_bp": float(last["gap"] * 1e4),
                   "gap_z_vs_oos": float(z),
                   "leverage": float(CreditGrades(last["S"], k * last["vix"] / 100, D * last["trend"]).leverage)},
        "v1_fixed_debt_out_of_sample": {"corr_levels": 0.657, "corr_monthly_changes": 0.881, "rmse_bp": 129.7,
                                        "latest_model_bp": 2.6, "note": "design error: debt held fixed for 23 years"},
    }
    (ROOT / "research/results_equity_credit.json").write_text(json.dumps(res, indent=2))
    plot(m, res)
    return res


def plot(m: pd.DataFrame, res: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 6.4), sharex=True,
                                 gridspec_kw={"height_ratios": [2.2, 1]})
    a1.plot(m.index, m["gz"] * 1e4, color="#1f3b73", lw=1.6, label="Bond market: GZ corporate spread")
    a1.plot(m.index, m["model"] * 1e4, color="#d9822b", lw=1.6, label="Equity-implied: CreditGrades on SPY + VIX")
    a1.axvspan(m.index[0], pd.Timestamp(FIT_END), color="0.92", lw=0)
    a1.text(pd.Timestamp("2004-03-01"), a1.get_ylim()[1] * 0.92, "fitted (2003-14)", color="0.35", fontsize=9)
    a1.text(pd.Timestamp("2015-06-01"), a1.get_ylim()[1] * 0.92, "frozen, out of sample", color="0.35", fontsize=9)
    a1.set_ylabel("5y spread (bp)")
    a1.legend(loc="upper right", frameon=False, fontsize=9)
    o = res["out_of_sample"]
    a1.set_title(f"Equity-implied vs bond-market credit spread  |  out of sample: "
                 f"level corr {o['corr_levels']:.2f}, monthly-change corr {o['corr_monthly_changes']:.2f}",
                 fontsize=10.5, loc="left")
    a2.fill_between(m.index, m["gap"] * 1e4, 0, where=m["gap"] >= 0, color="#1f3b73", alpha=0.55, lw=0)
    a2.fill_between(m.index, m["gap"] * 1e4, 0, where=m["gap"] < 0, color="#d9822b", alpha=0.55, lw=0)
    a2.axhline(0, color="0.3", lw=0.8)
    a2.set_ylabel("bonds - equity (bp)")
    a2.text(m.index[-1], m["gap"].iloc[-1] * 1e4, f"  {m['gap'].iloc[-1] * 1e4:+.0f}bp", fontsize=9, va="center")
    for a in (a1, a2):
        a.spines[["top", "right"]].set_visible(False)
        a.grid(axis="y", color="0.9", lw=0.6)
    fig.tight_layout()
    fig.savefig(ROOT / "charts/10_equity_credit.png", dpi=150)


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
