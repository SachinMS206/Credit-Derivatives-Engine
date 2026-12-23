"""Live layer on the committed snapshot of rates and traded CDX levels."""
import json
import math
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest

from creditengine import dates as D
from creditengine import live as L
from creditengine.live import UST_COLS, build_live, treasury_curve

DATA = Path(__file__).resolve().parents[1] / "data"
pytestmark = pytest.mark.skipif(not (DATA / "fred.csv").exists(), reason="no market data snapshot")


def test_treasury_curve_reprices_par_yields():
    yld = {"ust_1m": 4.3, "ust_3m": 4.32, "ust_6m": 4.5, "ust_1y": 4.6, "ust_2y": 4.7, "ust_3y": 4.72,
           "ust_5y": 4.76, "ust_7y": 4.83, "ust_10y": 4.93, "ust_20y": 5.35, "ust_30y": 5.31}
    asof = date(2026, 11, 30)
    yc = treasury_curve(asof, yld)
    spot = D.add_business_days(asof, 2)
    for col, n, kind in UST_COLS:
        if kind != "swap":
            continue
        end = D.modified_following(D.add_months(spot, 12 * n))
        sched = sorted(D.add_months(spot, 12 * n - 6 * k) for k in range(2 * n + 1))
        adj = [spot] + [D.modified_following(x) for x in sched[1:]]
        ann = sum(D.yearfrac_30360(a, b) * yc.df(b) for a, b in zip(adj[:-1], adj[1:]))
        assert yld[col] / 100 * ann == pytest.approx(yc.df(spot) - yc.df(end), abs=1e-12)


def test_build_live_on_snapshot():
    out = build_live()
    for k in ("IG", "HY"):
        c = out[k]["contract"]
        assert 0 < out[k]["spread_used_bp"] < 3000
        assert c["cs01_per_10mm"] > 0 and c["jtd_per_10mm"] > 0
        rows = c["options"]["rows"]
        assert rows[0]["payer_bp"] > rows[1]["payer_bp"] > rows[2]["payer_bp"]   # payer falls with strike
    assert np.all(np.diff([out["zero_rates_pct"][k] for k in ("1", "2")]) > -1)


def test_contract_price_matches_the_traded_cdx_price():
    """HY trades in price. Its quoted spread, put back through the engine, must return that price."""
    out = build_live()
    if out["HY"]["level_date"] != L.cdx_history("CDX.NA.HY")[-1]["date"]:
        pytest.skip("priced from today's trades")
    assert out["HY"]["contract"]["price"] == pytest.approx(float(L.cdx_history("CDX.NA.HY")[-1]["price"]), abs=0.05)


def _fake(n=300, beta=(-15.0, 8.0)):
    rng = np.random.default_rng(4)
    days = [date(2026, 1, 1) + timedelta(days=i) for i in range(n)]
    c, r = (100 * np.exp(np.cumsum(rng.normal(0, 0.004, n))) for _ in range(2))
    s = 350 + beta[0] * np.log(c / c[0]) * 100 + beta[1] * np.log(r / r[0]) * 100 + rng.normal(0, 0.2, n)
    return {d: (float(x), "2031-12-20") for d, x in zip(days, s)}, {d: (float(a), float(b)) for d, a, b in zip(days, c, r)}


def test_nowcast_recovers_known_betas_and_ignores_the_roll():
    cdx, etf = _fake()
    nc = L.fit_nowcast("CDX.NA.HY", cdx, etf)
    assert nc and nc.beta_credit == pytest.approx(-15, abs=0.3) and nc.beta_rates == pytest.approx(8, abs=0.3) and nc.r2_oos > 0.95
    half = sorted(cdx)[150]     # a roll that jumps 100bp must not change the fit
    rolled = {d: ((v + 100, "2032-06-20") if d >= half else (v, m)) for d, (v, m) in cdx.items()}
    assert L.fit_nowcast("CDX.NA.HY", rolled, etf).beta_credit == pytest.approx(nc.beta_credit, abs=0.1)
    assert L.fit_nowcast("CDX.NA.HY", dict(list(cdx.items())[:50]), etf) is None


def test_nowcast_moves_only_on_a_later_day():
    def nc():
        return L.Nowcast("CDX.NA.HY", 360.0, "2026-12-22", -17.0, 9.0, 0.5)

    def q(day):
        return {"HYG": {"last": 101.0, "prevClose": 100.0, "timestamp": day}, "IEI": {"last": 100.0, "prevClose": 100.0, "timestamp": day}}
    assert L.apply_nowcast(nc(), q("2026-12-22T20:00:00"), "HYG", "IEI").move_bp is None
    moved = L.apply_nowcast(nc(), q("2026-12-23T15:00:00"), "HYG", "IEI")
    assert moved.move_bp == pytest.approx(-17 * math.log(1.01) * 100) and moved.live_bp == pytest.approx(360 + moved.move_bp)
    assert L.apply_nowcast(nc(), {}, "HYG", "IEI").move_bp is None


def test_todays_trades_are_used_when_there_are_any(tmp_path, monkeypatch):
    for f in ("fred.csv", "cdx_daily.csv", "sofr_curve.csv"):
        (tmp_path / f).write_text((DATA / f).read_text())
    monkeypatch.setattr(L, "DATA", tmp_path)
    (tmp_path / "cdx_intraday.json").write_text(json.dumps({"date": "2099-01-05", "indices": {
        "CDX.NA.IG": {"last": 61.5, "unit": "bp", "maturity": "2103-12-20"}}}))
    out = build_live()
    assert out["IG"]["spread_used_bp"] == 61.5 and out["IG"]["level_date"] == "2099-01-05" and out["HY"]["level_date"] != "2099-01-05"


def test_refit_stores_only_fitted_numbers(tmp_path, monkeypatch):
    cdx, etf = _fake()
    monkeypatch.setattr(L, "DATA", tmp_path)
    (tmp_path / "private").mkdir()
    (tmp_path / "cdx_daily.csv").write_text("date,index,maturity,spread_bp\n" + "".join(
        f"{d},{i},{m},{v}\n" for i in L.NOWCAST_ETFS for d, (v, m) in cdx.items()))
    (tmp_path / "private/etf_daily.csv").write_text("date,LQD_adj,IEF_adj,HYG_adj,IEI_adj\n" + "".join(f"{d},{a},{b},{a},{b}\n" for d, (a, b) in etf.items()))
    assert set(L.refit_nowcasts()) == set(L.NOWCAST_ETFS)
    saved = json.loads((tmp_path / "nowcast.json").read_text())
    assert set(saved["CDX.NA.HY"]) == {"index", "close_bp", "close_date", "beta_credit", "beta_rates", "r2_oos"}
