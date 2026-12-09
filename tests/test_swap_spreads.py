"""Swap spreads from the reported SOFR swap curve."""
import importlib.util
import pathlib

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("swap_spreads", ROOT / "research" / "swap_spreads.py")
ss = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ss)


def test_swap_spread_is_swap_rate_minus_treasury_yield_in_bp():
    d = ss.swap_spreads()
    s = pd.read_csv(ROOT / "data" / "sofr_curve.csv")
    f = pd.read_csv(ROOT / "data" / "fred.csv").set_index("date")
    r = d[d["tenor_y"] == 10].iloc[-1]
    raw = s[(s["date"] == r["date"]) & (s["tenor_m"] == 120)].iloc[0]
    assert abs(r["spread_bp"] - (raw["rate"] * 100 - f.loc[r["date"], "ust_10y"]) * 100) < 0.01
    assert (d["trades"] >= ss.MIN_TRADES).all()


def test_spreads_are_negative_and_most_negative_at_the_long_end():
    w = ss.swap_spreads().pivot(index="date", columns="tenor_y", values="spread_bp").median()
    assert (w < 0).all()
    assert w[2] > w[10] > w[30]
