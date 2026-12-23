# Credit Derivatives Engine

[![PyPI](https://img.shields.io/pypi/v/creditengine)](https://pypi.org/project/creditengine/)
[![tests](https://github.com/SachinMS206/Credit-Derivatives-Engine/actions/workflows/tests.yml/badge.svg)](https://github.com/SachinMS206/Credit-Derivatives-Engine/actions/workflows/tests.yml)
[![Research note](https://img.shields.io/badge/research%20note-PDF-d9822b)](docs/research_note.pdf)
[![API docs](https://img.shields.io/badge/docs-API-1f63b8)](https://sachinms206.github.io/Credit-Derivatives-Engine/api/creditengine.html)

I wrote a library in Python that prices credit default swaps (CDS), and everything built on them, from scratch. Then I checked it against real trades and used it to test trading ideas.

## In one minute

- **It matches the market.** On 200 real CDX trades, the cash it calculates is within 0.01bp of notional of the cash that changed hands (median). It also matches Markit's published prices to $0.00035 on $10m.
- **It runs live.** The [dashboard](https://sachinms206.github.io/Credit-Derivatives-Engine/) reprices real Treasury, SOFR and CDX levels every 15 minutes in US hours.
- **The main finding is a negative one.** I registered three studies in advance and tested 81 ways to time credit. None beat simply holding hedged credit once I allowed for how many I had tried.
- **Three paper trades are being tracked,** with their rules fixed before entry: high yield against investment grade CDX, B against BB bonds, and the Treasury curve.

```bash
pip install creditengine          # core: NumPy and SciPy only
pip install "creditengine[aad]"   # adds fast risk with JAX
```

## Does it price like the market?

| Reference | Cases | Result |
|---|---|---|
| **Markit** upfront grid (5 maturities × 2 spreads × 2 recoveries, 2009 USD curve) | 20 | max error **$0.00035 on $10m** notional |
| **ISDA** accrual-rebate test cases (cdsmodel.com) | 10 | all exact to the cent |
| **Markit** EUR reconciliation, negative rates (2021) | 1 | −16,070.73 vs −16,070.7 |
| **QuantLib** `IsdaCdsEngine`, random term-structured curves, dates, coupons, recoveries | 300 | max upfront difference **1.1e-15** |
| **Real CDX IG trades**, DTCC public tape, 7 Dec 2026, SOFR curve from reported swaps | 200 | settlement cash within a median **0.009bp** of notional (0.12bp median over 2026) |

I built the discount curve myself, so this tests the curves, the date rules and the pricing together.

**A finding along the way.** QuantLib and the original ISDA code disagree on one day in the last coupon period. I built both versions. Markit's prices side with the ISDA code: the worst error is $0.00035, against $0.0020 the other way. [How I tested it](DETAILS.md#1-validation-does-it-price-like-the-market).

## How credit indices really trade

I cleaned a year of public trade reports: 196,000 CDX trades. More than half of the volume trades between 8am and noon in New York. When a new series launches, it takes over 80% of volume within three to five trading days.

![CDX volume by day and hour, and how fast each new series takes over](charts/12_cdx_microstructure.png)

## What it covers

| Area | What is there | Details |
|---|---|---|
| **Single-name CDS** | ISDA standard model, upfronts, CS01, jump to default | [2](DETAILS.md#2-single-name-quotes-in-risk-out), [18](DETAILS.md#18-single-name-cds-curves-from-real-trades) |
| **CDS indices and options** | Fair value, basis, index and single-name options, implied volatility | [3](DETAILS.md#3-index-basis-and-index-options), [13](DETAILS.md#13-single-name-cds-options), [17](DETAILS.md#17-implied-volatility-from-real-cdx-option-trades) |
| **Tranches** | Gaussian and Student-t copulas, base correlation | [4](DETAILS.md#4-tranches-and-the-correlation-skew) |
| **Risk** | Counterparty risk (CVA) with wrong-way risk, exact bucketed CS01 in one pass | [12](DETAILS.md#12-counterparty-risk-cva-with-wrong-way-risk), [14](DETAILS.md#14-adjoint-aad-risk-with-jax) |
| **Trading** | P&L that adds up on every step, trade sizing, a live relative-value trade | [5](DETAILS.md#5-trading-simulations), [10](DETAILS.md#10-trade-1-using-the-pricer-to-size-a-live-relative-value-trade) |
| **Research** | Timing credit, equity against credit, swap spreads, AI borrowers' bonds against their CDS | [7](DETAILS.md#7-can-you-time-credit-a-pre-registered-test), [11](DETAILS.md#11-equity-implied-credit-does-the-stock-market-price-credit-like-the-bond-market), [19](DETAILS.md#19-us-swap-spreads-from-the-public-tape), [20](DETAILS.md#20-bonds-against-cds-for-the-big-ai-borrowers) |

## Limits

- The index, tranche and simulation examples use a made-up market, because the curves of all 125 index members are not free. They are labelled as such.
- The three trades are on paper, and three trades prove nothing about skill. They are there to show the full process, with the result recorded either way.
- Some studies need ICE, Moody's, Cboe or Tiingo data that I may use but not republish. [Which ones, and how to rerun them](DETAILS.md#data).

## Run it

```bash
git clone https://github.com/SachinMS206/Credit-Derivatives-Engine && cd Credit-Derivatives-Engine
pip install -e ".[test]"
pytest -q                      # 205 tests, about a minute
python scripts/run_all.py      # the main numbers and charts, about 6 minutes
```

<details>
<summary>What is in each file</summary>

```
creditengine/
  dates.py     IMM dates, CDS2015 schedules, business-day rules, day counts
  curves.py    ISDA discount-curve bootstrap (deposits + swaps), piecewise-flat hazard curves
  cds.py       ISDA standard model: legs, upfront <-> spread, hazard bootstrap, CS01/RR01/IR01/JTD/theta
  index.py     intrinsic value, index basis, skew adjustment, Pedersen index options, Black comparison
  cds_option.py  single-name CDS options: forward legs from the ISDA engine, knockout Black, implied vol
  tranche.py   ASB recursion, Gaussian / Student-t / regime-mixture copulas, compound + base correlation, LHP
  structural.py  Merton and CreditGrades equity-implied credit; bridge to ISDA hazard curves
  cva.py       CVA on a bought CDS with a Gaussian-copula wrong-way-risk link
  aad.py       JAX adjoint: PV gradients to hazards, bucketed CS01 via the implicit-function theorem
  sim.py       curve-trade Monte Carlo with P&L attribution; delta-hedged equity-tranche risk grid
  market.py    synthetic CDX-IG-style market snapshot (see "Data" below)
scripts/run_all.py   reproduces every number and chart below (~6 min)
tests/               205 tests
pipeline/            data fetch (FRED, Tiingo) and dashboard build, run by GitHub Actions
research/            pre-registration, credit-timing study, hash-chained forward log
```

</details>

**Read more:** [DETAILS.md](DETAILS.md) has every result, method, limit and reference. The [research note](docs/research_note.pdf) is a short PDF version.

Student research, not investment advice.
