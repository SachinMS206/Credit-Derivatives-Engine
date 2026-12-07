"""Trade 1 tracker: frozen parameters, sizing and exit rules."""
import json
import sys
from pathlib import Path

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
    assert t.residual(348.0, 93.0, 3.67) == pytest.approx(6.69)


def _backdated(monkeypatch, registered):
    p = dict(PARAMS["params"], registered=registered)
    monkeypatch.setattr(t, "load_params", lambda: p)
    return t.run()


def test_beta_neutral_sizing(monkeypatch):
    r = _backdated(monkeypatch, "2026-11-20")
    assert r["status"] in {"OPEN", "CLOSED"}
    # IG CS01 is beta times HY CS01, so a parallel beta-consistent move is P&L-neutral before carry
    assert r["ig_cs01_usd"] == pytest.approx(PARAMS["params"]["beta"] * r["hy_cs01_usd"], rel=1e-3)
    assert 3_000 < r["hy_cs01_usd"] < 5_000          # ~4.1 RPV01 years on $10m
    assert r["series"][0]["pnl"] == 0


def test_void_when_signal_gone(monkeypatch):
    p = dict(PARAMS["params"], registered="2026-11-20", void_below_X_bp=100.0)
    monkeypatch.setattr(t, "load_params", lambda: p)
    assert t.run()["status"] == "VOID"
