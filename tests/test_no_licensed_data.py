"""ICE BofA, Moody's, Cboe and Tiingo data may be used but not republished. Nothing git tracks may hold it."""
import csv
import json
import pathlib
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
sys.path.insert(0, str(ROOT / "research"))
import fetch  # noqa: E402
import trade_tracker  # noqa: E402

LICENSED = ("_oas", "_yield", "moodys", "vix", "vxvcls", "_adj", "_close")


def test_public_files_hold_only_shareable_series():
    for path in (ROOT / "data").glob("*.csv"):
        with open(path) as f:
            head = [c.lower() for c in next(csv.reader(f))]
        assert not [c for c in head if any(x in c for x in LICENSED)], path.name


def test_private_files_are_never_tracked():
    try:
        tracked = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout")
    assert not [f for f in tracked if f.startswith("data/private/") or f.endswith(("etf_daily.csv", "live_quotes.json"))]


def test_fetch_splits_private_from_shared(tmp_path, monkeypatch):
    monkeypatch.setattr(fetch, "DATA", tmp_path)
    monkeypatch.setattr(fetch, "PRIVATE", tmp_path / "private")
    fetch.write_both("fred.csv", {"ust_2y": {"2026-01-02": 3.5}, "ig_oas": {"2026-01-02": 0.8, "2026-01-03": 0.9}}, ["ust_2y"])
    assert (tmp_path / "fred.csv").read_text().split() == ["date,ust_2y", "2026-01-02,3.5"]
    assert "ig_oas" in (tmp_path / "private/fred.csv").read_text()
    assert not [c for c in fetch.SHARED + fetch.SHARED_EXTRA if any(x in c.lower() for x in LICENSED)]


def test_trades_on_ice_spreads_publish_only_status_and_pnl():
    for n in (1, 3):
        t = json.loads((ROOT / f"research/trade_{n}.json").read_text())
        assert not [k for k in t if k.endswith("_bp")], n
        assert all(set(s) == {"date", "pnl"} for s in t.get("series", []))
    full = {"status": "OPEN", "entry_X_bp": 1.0, "pnl_usd": 5, "series": [{"date": "2026-12-07", "ig_bp": 90, "pnl": 5}]}
    assert trade_tracker.public(full) == {"status": "OPEN", "pnl_usd": 5, "series": [{"date": "2026-12-07", "pnl": 5}]}
