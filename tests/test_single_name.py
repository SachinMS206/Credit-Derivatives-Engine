"""Single-name tape: name normalisation and resolving the sign of reported cash."""
import pathlib
import sys
from datetime import date

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
sys.path.insert(0, str(ROOT / "research"))
import dtcc  # noqa: E402
import single_name_curves as S  # noqa: E402

from creditengine import cds as C  # noqa: E402
from creditengine.curves import DiscountCurve  # noqa: E402

TD = date(2026, 12, 7)
YC = DiscountCurve.flat(TD, 0.042)


def test_name_normalisation():
    assert dtcc.norm_name("Alphabet Inc.") == dtcc.norm_name("ALPHABET INC") == "ALPHABET"
    assert dtcc.norm_name("THE COCA-COLA COMPANY") == "COCA COLA"
    assert dtcc.norm_name("COREWEAVE;INC.") == "COREWEAVE"


def test_sec_sample_parses_named_trades():
    raw = pd.read_csv(ROOT / "tests" / "fixtures" / "dtcc_sec_credits_sample_2026_12_07.csv", low_memory=False)
    r = dtcc.sn_records(raw, TD)
    assert {"ALPHABET", "REPUBLIC OF TURKEY", "ORACLE"} <= set(r["entity"])
    assert set(r["coupon_bp"]) <= {100, 500}
    assert (r["spread_bp"].notna() | r["cash_frac"].notna()).all()


def _cash_for(spread_bp, coupon_bp, mat):
    cpn = coupon_bp / 1e4
    up = C.quoted_spread_to_upfront(TD, mat, spread_bp / 1e4, cpn, YC, 0.4)
    acc = cpn * C.CDS(TD, mat, cpn, 0.4).accrued_days() / 360
    return abs(up - acc)


def test_cash_sign_resolved_against_quoted_anchor():
    """A tight name (60bp on a 100bp coupon: buyer receives cash) and a wide one
    (280bp: buyer pays) are both mapped back to the right spread."""
    mat = date(2031, 12, 20)
    rows = []
    for ent, s in (("TIGHT", 60.0), ("WIDE", 280.0)):
        rows.append({"date": TD.isoformat(), "ts": "2026-12-07T15:00:00Z", "entity": ent, "name_raw": ent, "sector": "corporate",
                     "maturity": mat.isoformat(), "coupon_bp": 100, "spread_bp": s, "cash_frac": None, "years": 5.04})
        rows.append({"date": TD.isoformat(), "ts": "2026-12-07T15:00:00Z", "entity": ent, "name_raw": ent, "sector": "corporate",
                     "maturity": mat.isoformat(), "coupon_bp": 100, "spread_bp": None,
                     "cash_frac": _cash_for(s * 1.03, 100, mat), "years": 5.04})
    r = S.resolve(pd.DataFrame(rows), lambda d: YC)
    got = r[r["source"].astype(str).str.startswith("cash")].set_index("entity")["spread"]
    assert abs(got["TIGHT"] - 61.8) < 0.5 and abs(got["WIDE"] - 288.4) < 1.0
