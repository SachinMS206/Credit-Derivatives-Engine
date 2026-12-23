"""Trade 1 write-up: silent while open, mechanical once closed."""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research"))
import trade_1_report as R  # noqa: E402

PARAMS = {"beta": 3.67, "void_below_X_bp": -6.4, "hy_coupon_bp": 500, "ig_coupon_bp": 100}


def closed(reason, pnl):
    s = [{"date": "2026-12-07", "ig_bp": 100.0, "hy_bp": 377.7, "X_bp": 10.7, "pnl_hy": 0, "pnl_ig": 0, "pnl": 0},
         {"date": "2026-12-08", "ig_bp": 95.0, "hy_bp": 350.0, "X_bp": 1.4, "pnl_hy": 20000, "pnl_ig": -15000, "pnl": 5000},
         {"date": "2027-01-15", "ig_bp": 93.0, "hy_bp": 330.0, "X_bp": -11.3, "pnl_hy": 90000, "pnl_ig": -20000, "pnl": pnl}]
    return {"status": "CLOSED", "exit_reason": reason, "entry_date": "2026-12-07", "params": PARAMS,
            "entry_ig_bp": 100.0, "entry_hy_bp": 377.7, "entry_X_bp": 10.7, "target_X_bp": -13.6, "stop_X_bp": 25.2,
            "hy_notional": 10_000_000, "ig_notional": 34_737_052, "pnl_usd": pnl, "days_held": 27, "series": s}


def test_no_report_while_open():
    assert R.report({"status": "OPEN"}) is None
    assert R.report({"status": "AWAITING_ENTRY"}) is None


def test_closed_report_states_rule_and_pnl():
    r = R.report(closed("target", 70000))
    assert "the target was reached" in r and "made money: $70,000" in r
    assert "| **Total** | **$70,000** |" in r


def test_losing_trade_reported_as_loss():
    r = R.report(closed("stop", -42000))
    assert "the stop was hit" in r and "lost money: -$42,000" in r


def test_void_report():
    r = R.report({"status": "VOID", "entry_date": "2026-12-07", "entry_X_bp": -8.0, "params": PARAMS})
    assert "void" in r.lower() and "below the registered threshold of -6.4bp" in r and "-8.0" not in r
