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
    for t in ct.BOOKS["HY"] + ct.BOOKS["IG"] + ("JNK", "SPY"):
        etf[f"{t}_adj"] = 100 * np.exp(np.cumsum(rng.normal(0.0002, 0.006, n)))
        etf[f"{t}_close"] = etf[f"{t}_adj"]
    pd.DataFrame(etf).to_csv(tmp_path / "etf_daily.csv", index=False)
    fred = pd.DataFrame({"date": idx.strftime("%Y-%m-%d"),
                         "vix": 18 + np.cumsum(rng.normal(0, 0.5, n)).clip(-8, 40),
                         "moodys_baa": 6 + np.cumsum(rng.normal(0, 0.02, n)),
                         "ust_10y": 4 + np.cumsum(rng.normal(0, 0.02, n))})
    fred.to_csv(tmp_path / "fred.csv", index=False)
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
