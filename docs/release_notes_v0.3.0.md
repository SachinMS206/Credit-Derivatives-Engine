# creditengine 0.3.0

Real market data replaces the last proxies: the engine now discounts on a SOFR curve built from reported swaps, builds single-name CDS curves from real trades, and shows CDX trade by trade during the day.

## Engine
- `live.sofr_curve`: SOFR OIS discount curve bootstrapped from the same day's DTCC-reported USD SOFR swaps (about 21 tenors from 1 month to 40 years). The live dashboard now discounts on it.
- `dates.use_calendar("usny")` / `calendar_context`: optional New York (Fed) holiday calendar. The default stays ISDA weekends-only, which matched reported cash slightly better in testing.

## Real-trade validation
- Settlement cash the engine computes from each real CDX IG trade matches the reported cash within a **median 0.009bp of notional** (7 Dec 2026, 200 trades) on the SOFR curve, and a median 0.12bp across 249 days of 2026 (0.88bp on Treasuries).

## Data pipeline (`pipeline/dtcc.py`)
- **Intraday CDX**: `dtcc.py intraday` reads DTCC's ~20-second slice reports and publishes the last trade, range, change and a 15-minute series for CDX IG and HY, refreshed every 15 minutes on the live dashboard.
- **Single-name CDS** from the SEC-reported tape: cash-sign resolution, same-tenor anchoring, robust filtering and quote/cash consistency checks, with real curves for the most-traded names.
- CDX index-option implied vols (payer/receiver inferred from premiums), microstructure and roll study, and a year of backfilled CDX trades.

## Quality
- 185 tests (real DTCC rows as fixtures), ruff, mypy and a 90% coverage gate in CI.

Install: `pip install -U creditengine`
