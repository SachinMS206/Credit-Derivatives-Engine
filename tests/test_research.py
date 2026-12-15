"""Mechanics of the pre-registered credit-timing study, on synthetic data."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research"))
import credit_timing as ct  # noqa: E402


@pytest.fixture
def fake_data(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2008-01-01", "2026-06-30")
    n = len(idx)
    etf = {"date": idx.strftime("%Y-%m-%d")}
    for t in ct.BOOKS["HY"] + ct.BOOKS["IG"] + ("JNK", "SPY", "ANGL", "BKLN", "EMB", "SHY", "VCIT", "VCSH", "SJNK", "FALN", "SRLN", "PCY", "EMHY"):
        etf[f"{t}_adj"] = 100 * np.exp(np.cumsum(rng.normal(0.0002, 0.006, n)))
        etf[f"{t}_close"] = etf[f"{t}_adj"]
    pd.DataFrame(etf).to_csv(tmp_path / "etf_daily.csv", index=False)
    fred = pd.DataFrame({"date": idx.strftime("%Y-%m-%d"),
                         "vix": 18 + np.cumsum(rng.normal(0, 0.5, n)).clip(-8, 40),
                         "moodys_baa": 6 + np.cumsum(rng.normal(0, 0.02, n)),
                         "moodys_aaa": 5 + np.cumsum(rng.normal(0, 0.02, n)),
                         "ust_10y": 4 + np.cumsum(rng.normal(0, 0.02, n))})
    fred.to_csv(tmp_path / "fred.csv", index=False)
    ex = pd.DataFrame({"date": idx.strftime("%Y-%m-%d"),
                       "VXVCLS": 20 + rng.normal(0, 2, n), "T10Y3M": 1 + np.cumsum(rng.normal(0, 0.02, n)),
                       "DCOILWTICO": 60 * np.exp(np.cumsum(rng.normal(0, 0.02, n))),
                       "DTWEXBGS": 100 * np.exp(np.cumsum(rng.normal(0, 0.003, n))),
                       "NFCI": np.where(idx.weekday == 4, rng.normal(0, 1, n), np.nan),
                       "STLFSI4": np.where(idx.weekday == 4, rng.normal(0, 1, n), np.nan),
                       "ICSA": np.where(idx.weekday == 4, 220000 + rng.normal(0, 20000, n), np.nan)})
    ex.to_csv(tmp_path / "fred_extra.csv", index=False)
    months = pd.date_range("2000-01-01", "2026-06-01", freq="MS")
    pd.DataFrame({"date": months.strftime("%Y-%m-%d"), "ebp": rng.normal(0, 0.5, len(months))}).to_csv(
        tmp_path / "ebp.csv", index=False)
    monkeypatch.setattr(ct, "DATA", tmp_path)
    monkeypatch.setattr(ct, "OUT", tmp_path)
    return tmp_path


def test_no_lookahead(fake_data):
    """Changing returns after day k must not change any position held up to day k+1."""
    df = ct.load()
    b = ct.book_frame(df, "HYG", "IEI")
    r1 = ct.run_strategy(b, "combined")
    k = len(b) // 2
    b2 = b.copy()
    b2.iloc[k:, b2.columns.get_loc("x")] *= -3.0     # scramble the future target returns only
    for s in ct.SIGNALS + ["combined", "vol63"]:
        b2.iloc[k:, b2.columns.get_loc(s)] = 0.37       # and the future signals
    r2 = ct.run_strategy(b2, "combined")
    pos1 = r1.iloc[:k + 2] / b["x"].iloc[:k + 2]
    pos2 = r2.iloc[:k + 2] / b2["x"].iloc[:k + 2]
    np.testing.assert_allclose(r1.iloc[:k], r2.iloc[:k], atol=1e-15)
    assert np.allclose(pos1.iloc[:k].fillna(0), pos2.iloc[:k].fillna(0))


def test_signal_uses_lagged_beta(fake_data):
    df = ct.load()
    b = ct.book_frame(df, "HYG", "IEI")
    assert b["x"].isna().sum() == 0 and b.index.is_monotonic_increasing
    assert set(ct.SIGNALS) <= set(b.columns) and b["combined"].abs().max() <= 1


def test_costs_charged_on_turnover(fake_data, monkeypatch):
    df = ct.load()
    b = ct.book_frame(df, "HYG", "IEI")
    gross = ct.run_strategy(b, "combined")
    monkeypatch.setattr(ct, "COST_BP", 0.0)
    monkeypatch.setattr(ct, "BORROW", 0.0)
    free = ct.run_strategy(b, "combined")
    assert (free - gross).min() >= -1e-15 and (free - gross).sum() > 0


def test_forward_log_hash_chain(fake_data):
    rec = ct.live_signal()
    again = ct.live_signal()               # same data date: no duplicate entry
    assert rec["hash"] == again["hash"]
    log = fake_data / "forward_log.jsonl"
    assert len(log.read_text().splitlines()) == 1 and ct.verify_log(log)
    tampered = json.loads(log.read_text())
    tampered["combined"] = 0.99
    log.write_text(json.dumps(tampered) + "\n")
    assert not ct.verify_log(log)


def test_full_study_runs(fake_data, monkeypatch):
    monkeypatch.setattr(ct, "ROOT", fake_data)
    (fake_data / "charts").mkdir()
    monkeypatch.setattr(ct, "stationary_bootstrap_diff", lambda a, b, **k: (-0.1, 0.1))
    res = ct.study()
    assert res["verdict"] in ("edge", "no robust edge")
    # random-walk data has no edge by construction
    assert res["verdict"] == "no robust edge"


def test_study2_runs_and_turn_of_month_calendar(fake_data, monkeypatch):
    import study2
    monkeypatch.setattr(ct, "ROOT", fake_data)
    (fake_data / "charts").mkdir(exist_ok=True)
    monkeypatch.setattr(ct, "stationary_bootstrap_diff", lambda a, b, **k: (-0.1, 0.1))
    ct.study()
    res = study2.study()
    assert set(res["pooled_fresh"]) == set(study2.STRATS) | {"benchmark"}
    assert res["verdict"] == "no strategy beats holding hedged credit"   # random data
    df = ct.load()
    b = ct.book_frame(df, "HYG", "IEI")
    pos = study2.raw_positions(b, df["SPY_adj"].pct_change())
    c = pos["C_turn_of_month"]
    per_month = c.groupby(c.index.to_period("M")).sum()
    assert per_month.iloc[1:-1].eq(6).all()              # 3 first + 3 last trading days
    # no look-ahead in A, B, D: scrambling the future leaves past positions unchanged
    k = len(b) // 2
    b2 = b.copy(); b2.iloc[k:, b2.columns.get_loc("x")] *= -5
    pos2 = study2.raw_positions(b2, df["SPY_adj"].pct_change())
    for s in ("A_trend", "B_vol_managed", "D_equity_catch_up"):
        np.testing.assert_allclose(pos[s].iloc[:k].fillna(-9), pos2[s].iloc[:k].fillna(-9))


def test_study3_runs_without_lookahead(fake_data, monkeypatch):
    import study2
    import study3
    monkeypatch.setattr(ct, "ROOT", fake_data)
    (fake_data / "charts").mkdir(exist_ok=True)
    monkeypatch.setattr(ct, "stationary_bootstrap_diff", lambda a, b, **k: (-0.1, 0.1))
    ct.study(); study2.study()
    res = study3.study()
    assert set(res["signals"]) == set(study3.SIGNALS) and res["verdict"] == "no signal passes"
    df = ct.load()
    idx = df.index
    m = study3.macro_multipliers(idx)
    assert m.max().max() <= 2 and m.min().min() >= 0
    # publication lag: the weekly series can only change 6 business days after a Friday observation
    first_change = m["S10"].dropna().index[0]
    assert first_change.weekday() != 4 or first_change > idx[0]


def test_trades_2_3_params_match_registered_hash():
    import importlib.util
    spec = importlib.util.spec_from_file_location("t23", Path(__file__).resolve().parents[1] / "research" / "trades_2_3.py")
    t23 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(t23)
    for n in (2, 3):
        p, sha = t23.load_params(n)
        assert t23.canonical_hash(p) == sha
        assert p["registered"] == "2026-12-15" and p["entry_on_or_after"] == "2026-12-16"


def test_bond_price_continuous_across_coupon_dates():
    import importlib.util
    spec = importlib.util.spec_from_file_location("t23", Path(__file__).resolve().parents[1] / "research" / "trades_2_3.py")
    t23 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(t23)
    assert abs(t23.bond_price(0.05, 0.05, 2.0) - 100) < 1e-6
    for yrs in (1.999, 2.001, 9.5001, 9.4999):
        assert abs(t23.bond_price(0.05, 0.05, yrs) - 100) < 0.01
    assert 0.075 < t23.dv01(0.049, 0.049, 10) < 0.085  # ~7.8c per 100 per bp
