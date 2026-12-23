"""Download market data used by the live layer and the alpha research.

ICE BofA, Moody's and Cboe series (through FRED) and Tiingo prices may be used but not
republished. Everything is written to data/private/, which git ignores. Only series that are
free to share (Treasury yields, SOFR, Federal Reserve and other US government data) are copied to data/.

Sources (all free):
* FRED (official API with FRED_API_KEY; falls back to the keyless CSV link): Treasury constant-maturity yields, SOFR, ICE BofA IG/HY
  option-adjusted spreads and yields (FRED keeps the last 3 years), Moody's
  Aaa/Baa yields (long history), VIX.
* Tiingo (TIINGO_TOKEN): daily adjusted prices for credit, Treasury and
  equity ETFs since inception; IEX intraday quotes for the live nowcast.

Run by GitHub Actions. To rebuild the private files yourself, set your own free FRED_API_KEY and TIINGO_TOKEN.

    python pipeline/fetch.py daily     # refresh FRED + Tiingo daily history
    python pipeline/fetch.py live      # IEX quotes -> data/private/live_quotes.json
"""
from __future__ import annotations

import csv
import io
import json
import os
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PRIVATE = DATA / "private"

FRED = {
    # Treasury par (constant maturity) yields, %
    "DGS1MO": "ust_1m", "DGS3MO": "ust_3m", "DGS6MO": "ust_6m", "DGS1": "ust_1y", "DGS2": "ust_2y",
    "DGS3": "ust_3y", "DGS5": "ust_5y", "DGS7": "ust_7y", "DGS10": "ust_10y", "DGS20": "ust_20y",
    "DGS30": "ust_30y",
    "SOFR": "sofr",
    # ICE BofA option-adjusted spreads (%), effective yields (%)
    "BAMLC0A0CM": "ig_oas", "BAMLH0A0HYM2": "hy_oas", "BAMLC0A4CBBB": "bbb_oas",
    "BAMLH0A1HYBB": "bb_oas", "BAMLH0A2HYB": "b_oas", "BAMLH0A3HYC": "ccc_oas",
    "BAMLC0A0CMEY": "ig_yield", "BAMLH0A0HYM2EY": "hy_yield",
    # Moody's seasoned corporate yields (long history), %
    "DAAA": "moodys_aaa", "DBAA": "moodys_baa",
    "VIXCLS": "vix",
}
ETFS = ["LQD", "HYG", "JNK", "IEF", "IEI", "SHY", "TLT", "SPY", "AGG", "ANGL", "BKLN", "EMB",
        "VCIT", "VCSH", "SJNK", "FALN", "SRLN", "PCY", "EMHY"]
SHARED = [c for c in FRED.values() if c.startswith("ust_") or c == "sofr"]
FRED_EXTRA = ["VXVCLS", "T10Y3M", "NFCI", "STLFSI4", "ICSA", "DCOILWTICO", "DTWEXBGS"]
SHARED_EXTRA = [c for c in FRED_EXTRA if c != "VXVCLS"]        # VXVCLS is a Cboe index
EBP_URL = "https://www.federalreserve.gov/econres/notes/feds-notes/ebp_csv.csv"
UA = {"User-Agent": "credit-derivatives-engine/0.2 (github.com/SachinMS206/Credit-Derivatives-Engine)"}


def _get(url: str, retries: int = 4) -> bytes:
    for k in range(retries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001
            if k == retries - 1:
                raise
            print(f"retry {url.split('api_key=')[0][:60]}... ({e})", flush=True)
            time.sleep(5 * (k + 1))
    raise RuntimeError("unreachable")


def _fred_obs(sid: str) -> dict[str, float]:
    """One FRED series as {date: value}. Uses the official API when FRED_API_KEY is set
    (FRED started refusing the keyless CSV link from GitHub's runners in Dec 2026)."""
    key = os.environ.get("FRED_API_KEY", "").strip()
    if key:
        url = ("https://api.stlouisfed.org/fred/series/observations"
               f"?series_id={sid}&file_type=json&api_key={key}")
        obs = json.loads(_get(url))["observations"]
        return {o["date"]: float(o["value"]) for o in obs if o["value"] not in (".", "")}
    raw = _get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}").decode()
    rows = list(csv.reader(io.StringIO(raw)))[1:]
    return {d: float(v) for d, v in rows if v not in (".", "")}


def write_both(name: str, cols: dict[str, dict[str, float]], shared: list[str]) -> None:
    """Every series to data/private/, and only the shareable ones to data/."""
    PRIVATE.mkdir(parents=True, exist_ok=True)
    for path, keep in ((PRIVATE / name, list(cols)), (DATA / name, shared)):
        dates = sorted(set().union(*[cols[c].keys() for c in keep]))
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["date", *keep])
            for d in dates:
                w.writerow([d] + [cols[c].get(d, "") for c in keep])


def fetch_fred() -> None:
    cols: dict[str, dict[str, float]] = {}
    for sid, name in FRED.items():
        cols[name] = _fred_obs(sid)
        print(f"FRED {sid}: {len(cols[name])} obs, last {max(cols[name]) if cols[name] else '-'}", flush=True)
    write_both("fred.csv", cols, SHARED)


def fetch_fred_extra() -> None:
    """Study 3 signal inputs (raw FRED ids as column names) and the Gilchrist-Zakrajsek EBP."""
    cols: dict[str, dict[str, float]] = {}
    for sid in FRED_EXTRA:
        cols[sid] = _fred_obs(sid)
        print(f"FRED {sid}: {len(cols[sid])} obs", flush=True)
    write_both("fred_extra.csv", cols, SHARED_EXTRA)
    try:
        raw = _get(EBP_URL).decode()
        rows = list(csv.DictReader(io.StringIO(raw)))
        with open(DATA / "ebp.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["date", "gz_spread", "ebp"])
            for r in rows:
                w.writerow([r["date"][:10], r.get("gz_spread", ""), r["ebp"]])
        print(f"EBP: {len(rows)} months, last {rows[-1]['date']}", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"EBP download failed: {e}", flush=True)


def fetch_tiingo_daily(token: str) -> None:
    PRIVATE.mkdir(parents=True, exist_ok=True)
    out = {}
    for t in ETFS:
        url = f"https://api.tiingo.com/tiingo/daily/{t}/prices?startDate=2002-01-01&token={token}"
        js = json.loads(_get(url))
        out[t] = {r["date"][:10]: (r["adjClose"], r["close"]) for r in js}
        print(f"Tiingo {t}: {len(out[t])} days, last {max(out[t])}", flush=True)
        time.sleep(1)
    dates = sorted(set().union(*[v.keys() for v in out.values()]))
    with open(PRIVATE / "etf_daily.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["date"] + [f"{t}_adj" for t in ETFS] + [f"{t}_close" for t in ETFS])
        for d in dates:
            w.writerow([d] + [out[t].get(d, ("", ""))[0] for t in ETFS] + [out[t].get(d, ("", ""))[1] for t in ETFS])


def fetch_live(token: str) -> None:
    url = f"https://api.tiingo.com/iex/?tickers={','.join(ETFS)}&token={token}"
    js = json.loads(_get(url))
    quotes = {}
    for q in js:
        px = q.get("tngoLast") or q.get("last") or q.get("mid")
        quotes[q["ticker"].upper()] = {"last": px, "prevClose": q.get("prevClose"),
                                       "timestamp": q.get("timestamp")}
    payload = {"fetched": datetime.now(timezone.utc).isoformat(timespec="seconds"), "quotes": quotes}
    PRIVATE.mkdir(parents=True, exist_ok=True)
    (PRIVATE / "live_quotes.json").write_text(json.dumps(payload, indent=1))
    print(f"live quotes for {len(quotes)} ETFs")


def main() -> None:
    DATA.mkdir(exist_ok=True)
    mode = sys.argv[1] if len(sys.argv) > 1 else "daily"
    token = os.environ.get("TIINGO_TOKEN", "")
    if mode == "daily":
        fetch_fred()
        fetch_fred_extra()
        if token:
            fetch_tiingo_daily(token)
        else:
            print("TIINGO_TOKEN not set: skipping ETF history", flush=True)
    elif mode == "live":
        if token:
            fetch_live(token)
        else:
            print("TIINGO_TOKEN not set: no live quotes", flush=True)


if __name__ == "__main__":
    main()
