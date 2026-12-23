"""Trade 1 tracker: frozen parameters, sizing and exit rules."""
import json
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import research.trade_tracker as t  # noqa: E402

PARAMS = json.loads((ROOT / "research" / "trade_1_params.json").read_text())


def test_registered_hash_matches():
    assert t.canonical_hash(PARAMS["params"]) == PARAMS["sha256"]
    assert t.load_params() == PARAMS["params"]


def test_tampered_params_refuse_to_run(monkeypatch, tmp_path):
    bad = {"params": dict(PARAMS["params"], target_X_bp=-5.0), "sha256": PARAMS["sha256"]}
    path = tmp_path / "p.json"
    path.write_text(json.dumps(bad))
    monkeypatch.setattr(t, "PARAMS_PATH", path)
    with pytest.raises(SystemExit):
        t.load_params()


def test_residual():
    assert t.residual(350.0, 100.0, 3.67) == pytest.approx(-17.0)


def _market(monkeypatch, hy_path, ig=100.0, start=date(2026, 12, 7)):
    """Made-up spreads (bp) and a flat 4% curve. The real ones are licensed, so tests never use them."""
    days = [start + timedelta(days=i) for i in range(len(hy_path))]
    cols = {c: np.full(len(days), 4.0) for c, _, _ in t.UST_COLS}
    cols |= {"ig_oas": np.full(len(days), ig / 100), "hy_oas": np.array(hy_path) / 100}
    monkeypatch.setattr(t, "load_csv", lambda path: (days, cols))


def test_beta_neutral_sizing(monkeypatch):
    _market(monkeypatch, [375.0, 375.0, 376.0])                # X = +8bp at entry
    r = t.run()
    assert r["status"] == "OPEN" and r["entry_X_bp"] == pytest.approx(8.0)
    # IG CS01 is beta times HY CS01, so a parallel beta-consistent move is P&L-neutral before carry
    assert r["ig_cs01_usd"] == pytest.approx(PARAMS["params"]["beta"] * r["hy_cs01_usd"], rel=1e-3)
    assert 3_000 < r["hy_cs01_usd"] < 5_000          # ~4.1 RPV01 years on $10m
    assert r["series"][0]["pnl"] == 0
    assert r["series"][2]["pnl"] < r["series"][1]["pnl"]       # selling HY protection loses when HY widens


@pytest.mark.parametrize("hy, reason", [([375.0, 353.0, 375.0], "target"), ([375.0, 390.0, 375.0], "stop"), ([375.0] * 70, "time")])
def test_exit_rules(monkeypatch, hy, reason):
    _market(monkeypatch, hy)
    r = t.run()
    assert (r["status"], r["exit_reason"]) == ("CLOSED", reason)
    assert (r["pnl_usd"] < 0) == (reason == "stop") and r["days_held"] == (60 if reason == "time" else 1)


def test_void_when_signal_gone(monkeypatch):
    _market(monkeypatch, [350.0, 350.0])                       # X = -17bp, below the registered -6.4bp
    assert t.run()["status"] == "VOID"


def test_waits_for_the_registered_day(monkeypatch):
    _market(monkeypatch, [375.0, 375.0], start=date(2026, 12, 1))
    assert t.run()["status"] == "AWAITING_ENTRY"
