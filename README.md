# Credit Derivatives Engine

[![PyPI](https://img.shields.io/pypi/v/creditengine)](https://pypi.org/project/creditengine/)
[![tests](https://github.com/SachinMS206/Credit-Derivatives-Engine/actions/workflows/tests.yml/badge.svg)](https://github.com/SachinMS206/Credit-Derivatives-Engine/actions/workflows/tests.yml)
[![Research note](https://img.shields.io/badge/research%20note-PDF-d9822b)](docs/research_note.pdf)
[![API docs](https://img.shields.io/badge/docs-API-1f63b8)](https://sachinms206.github.io/Credit-Derivatives-Engine/api/creditengine.html)

A credit derivatives pricing and risk library written from scratch in Python. It covers:

- **single-name CDS** under the ISDA Standard Model;
- **CDS indices** (CDX / iTraxx): intrinsic value, basis and skew adjustment;
- **index options** with front-end protection (Pedersen model);
- **synthetic CDO tranches**: Gaussian and Student-t copulas, plus base correlation;
- **trading simulations**: every trade fully revalued, with a P&L explain that has to close;
- **single-name CDS options**: knockout Black on the ISDA forward spread, checked against QuantLib;
- **equity-implied credit**: Merton and CreditGrades, bridged into ISDA hazard curves;
- **counterparty risk**: CVA on a CDS with wrong-way risk, semi-analytic and Monte Carlo;
- **adjoint (AAD) risk**: JAX gradients through the ISDA legs and the bootstrap, giving exact bucketed CS01 for a whole book in one pass.

```bash
pip install creditengine          # core
pip install "creditengine[aad]"   # + JAX adjoint risk
```

**Live dashboard:** [sachinms206.github.io/Credit-Derivatives-Engine](https://sachinms206.github.io/Credit-Derivatives-Engine/). It shows real CDX, Treasury and SOFR levels priced through the engine, every on-the-run CDX trade from the DTCC public tape (with the engine checked against each trade's reported cash), **real intraday CDX IG and HY levels** from DTCC's ~20-second slice reports, a test of how well credit ETFs predict CDX, refreshed every 15 minutes in US hours, the live Trade 1 position, and a hash-chained forward test.

The core library has no dependencies beyond NumPy and SciPy. QuantLib is used only in the tests, as an independent check.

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
tests/               187 tests
pipeline/            data fetch (FRED, Tiingo) and dashboard build, run by GitHub Actions
research/            pre-registration, credit-timing study, hash-chained forward log
```

---

## 1. Validation: does it price like the market?

A pricer is only useful if it matches the numbers the market settles on. The CDS pricer is checked against three independent references and against real trades:

| Reference | Cases | Result |
|---|---|---|
| **Markit** upfront grid (5 maturities × 2 spreads × 2 recoveries, 2009 USD curve) | 20 | max error **$0.00035 on $10m** notional |
| **ISDA** accrual-rebate test cases (cdsmodel.com) | 10 | all exact to the cent |
| **Markit** EUR reconciliation, negative rates (2021) | 1 | −16,070.73 vs −16,070.7 |
| **QuantLib** `IsdaCdsEngine`, random term-structured curves, dates, coupons, recoveries | 300 | max upfront difference **1.1e-15** |
| **Real CDX IG trades**, DTCC public tape, 7 Dec 2026, SOFR curve from reported swaps (section 15) | 200 | settlement cash within a median **0.009bp** of notional (0.12bp median over 2026) |

The discount curve is my own bootstrap of the deposits and swaps, not one taken from QuantLib. So the Markit match tests the curve construction, the schedule rules (IMM dates, step-in, T+3 settlement, the extra accrual day on the last period) and the leg integrals together.

**A finding along the way.** QuantLib and the original ISDA C code disagree on one convention. For the last coupon period, QuantLib observes survival on the day before the *payment* date. The ISDA code instead sets the last accrual end to maturity + 1 and observes one day earlier, which is the *maturity date* itself (`cds.c`, `feeleg.c`).

I implemented the ISDA version as the default and QuantLib's as a switch. Against Markit's grid, the ISDA convention's worst error is $0.00035, against $0.0020 for QuantLib's. Markit sides with the C code, and that comparison is a test in `tests/test_isda_reference.py`.

The rest of the library is checked by construction:
- tranches across the capital structure add up exactly to the index;
- the 0–100% tranche doesn't depend on correlation;
- the default-count recursion matches 200,000-path Monte Carlo, for both the Gaussian and the Student-t copula;
- the finite-pool model converges to the Vasicek large-pool limit;
- index-option put–call parity holds to 1e-18;
- base correlation reprices its own inputs to 1e-13;
- the P&L explain closes to machine precision on every simulated step.

---

## 2. Single name: quotes in, risk out

![Single name](charts/01_single_name_curve.png)

**The trade:** buy **$10m of 5y protection** with a 100bp coupon, on a name quoted at 70 / 95 / 115 / 150 / 172 / 190bp (1–10y).

| | |
|---|---|
| Clean upfront | 2.22% of notional |
| Cash at settlement (T+3) | $202,391 (the $222k upfront less a $20,000 accrued rebate) |
| Risky duration | 4.45 |
| CS01 (+1bp on every quote, curve rebootstrapped) | +$4,354 |
| RR01 (+1% recovery, spreads held) | −$187 |
| IR01 (+1bp rates) | −$56 |
| Jump to default | +$5.78m |
| Theta (1 day, curves unchanged) | −$102 |

---

## 3. Index, basis and index options

The synthetic CDX IG portfolio has 125 names. Their **intrinsic spreads** (the index priced from its constituents) are 34.1 / 48.5 / 56.2 / 67.7bp at 3 / 5 / 7 / 10y. The index trades **1.5bp wide** of intrinsic at 5y.

Before the constituent curves can be used for anything index-linked, they are **skew-adjusted**. A hazard multiplier per maturity bucket (1.029, 1.032, 1.045, 1.040) makes them reprice the index exactly at every maturity. This is the standard desk step before pricing tranches or options.

![Index options](charts/02_index_options.png)

**Index options** are priced with **Pedersen (2003)**. A payer exercises into long protection at the strike spread *and* collects the losses on names that default before expiry, known as front-end protection (FEP).

The spread at expiry is log-normal. Its centre is solved so that the expected exercise value matches the loss-adjusted forward, including FEP. The payoff then compares that exercise value with the strike's upfront value, rather than with spreads.

For a Mar-27 expiry with the index at 50bp and 45% vol:

| ATM (50bp strike) | Pedersen | Black on spread |
|---|---|---|
| Payer | **30.0bp** | 20.7bp |
| Receiver | **15.0bp** | 20.7bp |

The naive Black model misprices the at-the-money payer by about a third. Two things drive it:
- **Front-end protection** is worth 14.6bp.
- **The adjusted forward is 53.5bp, not 50bp.** The index forward needs adjusting because coupons are fixed and the strike is set in spread, not upfront.

Put–call parity holds to 1e-18 at every strike.

---

## 4. Tranches and the correlation skew

![Base correlation](charts/03_base_correlation.png)

**The market:** tranche prices come from a Gaussian copula with two regimes (calm, ρ = 0.15, 90% weight; stressed, ρ = 0.85, 10% weight). Every name keeps its own marginal default probability, so the index is still repriced exactly. Results at a 100bp running coupon:

| Tranche | Upfront | Base corr. | Compound corr. |
|---|---|---|---|
| 0–3% | 46.6% | 20.2% | 20.2% |
| 3–7% | 8.5% | 22.8% | **no solution** |
| 7–15% | −2.8% | 33.2% | 17.6% |
| 15–100% | −4.7% | – | – |

What this shows:
- **Base correlation slopes upward.** The market's fat loss tail can't be fitted with a single Gaussian correlation. The right-hand chart shows the stressed regime's second hump at 20–25% loss.
- **Compound correlation has no solution for the 3–7% mezzanine.** No flat correlation reprices it. This is the classic failure that made desks switch to base correlation.
- **Bespoke tranches priced off interpolated base correlation are close but not exact.** A 5–10% tranche is off by 2.3bp of notional and a 10–15% tranche by 10.7bp. That error is the model risk of the standard method.
- **A Student-t copula (ν = 5) does *not* produce the skew.** Its base correlation is flat at about 39–40%, because its tail dependence fattens both ends of the distribution. A stressed-regime model does better. I expected the t-copula to work; the numbers said otherwise.

---

## 5. Trading simulations

### 5a. One curve trade, two hedge ratios

The trade **sells 10y protection and buys 5y protection** on a 150bp name: a curve flattener. It is simulated for one year with weekly full ISDA revaluation, 1,000 paths, stochastic spreads (log-OU, 50% vol) and random default.

![Curve trade](charts/04_curve_trade.png)

| | CS01-neutral | JTD-neutral |
|---|---|---|
| 5y / 10y notional | $20.1m / $10m | $10m / $10m |
| Mean P&L | −$140k | −$27k |
| Stdev | $538k | $297k |
| 1% VaR / ES | $291k / $291k | $794k / $927k |
| Mean P&L if no default / if default | −$185k / **+$6.2m** | −$30k / +$0.45m |
| Carry / spread delta / convexity / default | −$203k / −$4k / +$23k / +$44k | −$11k / +$21k / −$41k / +$4k |

**The point:** "hedged" means different things. Neutralising CS01 kills spread risk, but leaves the book net long $10m of protection. It pays about $200k a year of negative carry and roll-down for a jump-to-default windfall. Neutralising jump-to-default instead removes the default risk and nearly all the carry, but leaves spread and curve risk. A trader has to choose which risk they want to hold.

The P&L attribution (carry, delta, convexity, default) is checked against full revaluation on every weekly step of every path. The maximum error is 0.

### 5b. Delta-hedged equity tranche: the desk risk report

The book is **long $10m of 0–3% equity protection**, delta-hedged by selling **13.7×** that notional of index protection. It is revalued under combined index-spread shocks and idiosyncratic defaults (the widest names default first):

![Tranche hedge grid](charts/05_tranche_hedge_grid.png)

The grid reads like an options book:
- **Short gamma.** The delta hedge holds for small moves but loses on large moves either way (−$392k at −50%, −$964k at +100%). Equity protection can't pay more than 100%, so its value is concave in spreads.
- **Long idiosyncratic default.** Each early default makes about $0.5m, because the equity tranche absorbs the whole loss while the index hedge pays out only 1/125 of it.
- **Positive carry.** The book earns **+$65k per quarter** if nothing happens.
- **Short correlation.** Correlation up 5 points costs **−$361k**.

This is the 2005 "correlation crisis" trade seen from the other side.

---

## 6. Live market layer

GitHub Actions pulls Treasury yields, SOFR and the DTCC swap tape every evening, and today's CDX trades and ETF quotes every 15 minutes in US hours. Each refresh:
- bootstraps a **Treasury discount curve** from par yields with the same ISDA bootstrap;
- prices the **5y CDX IG and HY contracts** at the last level they actually traded (100bp and 500bp coupons): upfront, CS01, jump-to-default, implied default probability and 3-month Pedersen options. HY trades in price, so the engine converts it to a spread and back; on 22 December 2026 that returned 105.568 against a traded 105.564;
- **tests whether credit ETFs predict CDX**. Daily CDX spread changes are regressed on same-day credit-ETF and Treasury-ETF returns, skipping roll days. On 256 daily moves to December 2026, out-of-sample R² is **0.51 for HY and only 0.09 for IG**. An earlier version was fitted on ICE BofA cash-bond spreads instead, over three years, and gave 0.61 for HY and 0.42 for IG.

## 7. Can you time credit? A pre-registered test

[`research/PREREGISTRATION.md`](research/PREREGISTRATION.md) was committed *before* any ETF history was downloaded (see the git log). It fixes:
- four published signals: equity momentum spillover, credit momentum, VIX regime and Baa spread value;
- a 10% vol target, weekly rebalancing, a full day's execution lag, and 3bp costs plus short borrow;
- development (to 2019), validation (2020–23) and an untouched **holdout (2024–)**;
- a benchmark of simply holding duration-hedged credit;
- four pass criteria.

![Credit timing](charts/06_credit_timing.png)

| Duration-hedged book | Combined signal Sharpe: dev / val / holdout | Always-long Sharpe: dev / val / holdout |
|---|---|---|
| HY (HYG vs IEI) | −0.27 / +0.10 / −0.04 | +1.07 / −0.12 / +0.72 |
| IG (LQD vs IEF) | +0.45 / +0.54 / **−0.43** | +0.36 / −0.14 / +0.03 |
| HY robustness (JNK) | −0.10 / +0.23 / −0.00 | +0.95 / −0.13 / +0.69 |

**Verdict: no robust edge.** The HY combined strategy fails all four criteria. The bootstrap 95% CI for its Sharpe minus the benchmark's is [−1.51, −0.12], so timing is significantly *worse* than holding the credit risk premium. Most of the HY premium is earned in the calm periods these signals tell you to sit out.

IG is the instructive near-miss. The combined signal beat the benchmark through development and validation (15 years), then lost in the holdout (−0.43). That is exactly the failure a holdout exists to catch.

One check after the fact: the value signal needs 3 years of history, so the signal strategies start flat. Restricting every strategy to the common sample doesn't change any conclusion (HY combined −0.14 vs benchmark +0.50).

The signal is still published daily into a SHA-256 hash-chained log ([`research/forward_log.jsonl`](research/forward_log.jsonl)), building a tamper-evident live record from 1 Dec 2026.

## 8. Study 2: can anything beat holding hedged credit?

Study 1 showed the premium is earned in calm periods and is expensive to short. So [`PREREGISTRATION_2.md`](research/PREREGISTRATION_2.md) tests five strategies that **keep the carry** and only vary how much is held:
- **A: long/flat trend;**
- **B: volatility-managed carry** (Moreira & Muir);
- **C: turn-of-month flows;**
- **D: equity-to-credit catch-up;**
- **E: an equal-weight ensemble.**

HY and IG had already been seen, so the real test is on **three ETFs nobody had looked at**: fallen angels (ANGL), leveraged loans (BKLN) and EM sovereigns (EMB). The pre-registration and code were committed before their prices were downloaded, and everything is deflated for **all 43 trials** across both studies.

![Study 2](charts/07_study2.png)

| Fresh books, pooled (2016–2026) | Sharpe | Deflated SR (43 trials) | Max drawdown | Passed |
|---|---|---|---|---|
| Benchmark: always long, hedged | 0.53 | – | −32% | – |
| A: trend | 0.49 | 0.24 | −29% | ❌ |
| B: vol-managed | 0.66 | 0.41 | −17% | ❌ |
| C: turn-of-month | 0.68 | 0.43 | −9% | ❌ |
| D: equity catch-up | 0.67 | 0.42 | −30% | ❌ |
| **E: ensemble** | **0.88** | 0.67 | **−13%** | ❌ |

**Verdict: no strategy beats holding hedged credit at the pre-registered bar.**

The ensemble is the near-miss:
- On data it had never seen, it raised the Sharpe from 0.53 to 0.88 and cut the drawdown from 32% to 13%.
- But the bootstrap CI of its Sharpe advantage is [−0.09, +0.70], so it doesn't exclude zero.
- Its deflated Sharpe after 43 trials is 0.67, short of the 0.95 bar.
- On IG it trailed the benchmark (0.15 vs 0.20).

That is the textbook profile of "promising, not proven". So it is now tracked in the hash-chained live log next to Study 1's signal, and the forward record will settle it.

## 9. Study 3: a sweep of 19 signals from the literature

[`PREREGISTRATION_3.md`](research/PREREGISTRATION_3.md) lists 18 published or well-motivated predictors, plus their ensemble:
- trend at several horizons (Moskowitz–Ooi–Pedersen) and equity momentum spillover;
- the SPY 200-day filter (Faber);
- VIX level and term structure (Moreira–Muir, Johnson);
- the default and term spreads (Fama–French);
- Chicago Fed financial conditions and St. Louis Fed financial stress;
- jobless-claims momentum, oil and the dollar;
- the Gilchrist–Zakrajšek **excess bond premium**;
- short-term reversal, the Halloween effect, and equity-to-credit catch-up.

All use conservative publication lags. The pre-registration and code were committed before any of the new data or the **seven fresh test ETFs** (VCIT, VCSH, SJNK, FALN, SRLN, PCY, EMHY) were downloaded. Everything is deflated for **81 trials** across the three studies.

![Study 3](charts/08_study3.png)

**Verdict: no signal passes.** Ten of 19 beat holding hedged credit on the fresh ETFs. The leaders were 1-month trend (Sharpe 1.12 vs 0.33), 3-month equity momentum (1.07) and financial-conditions loosening (1.05), but none clears a 0.95 deflated Sharpe after 81 trials. The excess bond premium is the only one whose bootstrap CI excludes zero, and its deflated Sharpe is just 0.37.

**Why they fail, from a diagnostic that is not part of the pass test** ([`results_study3_diagnostics.json`](research/results_study3_diagnostics.json)): the leaders are all *risk-off filters*, and the fresh sample starts in 2018, so most of their edge is sidestepping March 2020.
- Without Feb–May 2020, the benchmark's fresh-ETF Sharpe rises from 0.35 to 0.97, and the leaders' advantage shrinks to about +0.1 to +0.3.
- On LQD through 2008, 1-month trend avoided the crisis (+4% vs −20%) but then lagged from 2010 on.

The **financial-conditions (NFCI) filter** is the most consistent. It beats the benchmark on the fresh and seen pools, after removing Covid, and on HYG (0.80 vs 0.61) and LQD (0.68 vs 0.38) since 2010. So it joins the hash-chained live log as a second tracked candidate.

**What three studies and 81 trials add up to:** the hedged credit risk premium is real, and simply holding it at a constant risk budget is very hard to beat. What helps most is getting out ahead of crashes, and with only two or three crashes in the data no backtest can prove that skill. That's why the candidates are tracked live, not claimed.

## 10. Trade 1: using the pricer to size a live relative-value trade

The studies above ask whether a *signal* works. This asks the trader's question: given a view, how do you put it on and size it? [Trade 1](research/TRADE_1.md) is a single pre-registered, beta-neutral **CDX HY vs IG compression** trade:

* **Setup.** After the late-November 2026 risk-off move, the residual `X = HY OAS − 3.67 × IG OAS` stood at +6.7bp versus a 3-year median of −13.6bp (σ 14.5bp, 92nd percentile). With the VIX back to 18.5, the view is that HY retraces its excess widening relative to IG.
* **Position.** Sell $10m CDX HY 5y protection (500bp coupon) and buy CDX IG 5y protection sized so that IG CS01 = 3.67 × HY CS01, both computed by this engine at entry (about $4.1k/bp HY against $15k/bp IG, roughly $32-34m IG notional). Net carry is positive.
* **Rules.** Frozen and hashed before entry: enter at the first close on or after 7 December 2026; target X ≤ −13.6bp; stop one σ against; 60-trading-day time stop.
* **Tracking.** [`research/trade_tracker.py`](research/trade_tracker.py) reprices both legs through the ISDA engine every weekday (quoted spread → upfront, Treasury curve rebuilt daily, Act/360 coupon accrual). ICE spreads may not be republished, so the rules run on a private copy and only status and P&L go to [`research/trade_1.json`](research/trade_1.json) and the live dashboard. It refuses to run if the registered parameters have been edited.

It is a paper trade whose rules run on ICE OAS proxies (registered before the real CDX feed existed; shadow marks at real CDX levels are in section 15), and one trade is not evidence of skill; the point is the workflow from view to CS01-based sizing to rule-based risk management, with the record kept honestly whichever way it goes.

## 11. Equity-implied credit: does the stock market price credit like the bond market?

[`creditengine/structural.py`](creditengine/structural.py) implements **Merton (1974)** and **CreditGrades** (Finger et al. 2002), the model capital-structure desks use to compare a company's equity with its credit. In CreditGrades, default comes when assets first hit an *uncertain* barrier, which gives positive short-dated spreads where Merton gives almost none.

* **Validation.** The closed-form CreditGrades spread equals direct numerical integration of its survival curve to 1e-7 relative, and the survival curve agrees with a Brownian-bridge Monte Carlo of the barrier model. `hazard_curve_from_survival` turns any model survival curve into an ISDA hazard curve, so equity-implied credit prices through the same engine as market CDS.
* **Real-data test** ([`research/equity_credit.py`](research/equity_credit.py)). CreditGrades on the S&P 500 and VIX, with debt tied to the index's 5-year trend, against the Gilchrist-Zakrajsek corporate bond spread. Two parameters were fitted on 2003-14, then frozen. **Out of sample (2015-2026, 142 months), the monthly-change correlation is 0.89**; the level correlation is 0.55 and the RMSE 53bp. The latest reading (Oct 2026) has bonds about 47bp tighter than equity implies, but that is within the normal range (z = -0.6).
* **Disclosed change.** The first run held debt fixed for 23 years, so model leverage drifted to nothing and the model spread fell to 3bp. That was a design error, fixed by tying debt to the equity trend; both versions are recorded in the script and results file.

![Equity-implied vs bond spread](charts/10_equity_credit.png)

It is an index-level illustration (SPY is not the bond issuers' equity, and GZ is a bond spread, not CDS), and descriptive: no trading rule is claimed.

## 12. Counterparty risk: CVA with wrong-way risk

[`creditengine/cva.py`](creditengine/cva.py) prices the CVA on CDS protection bought from a dealer who can default, with the dealer's and reference entity's default times linked by a Gaussian copula (Hull and White 2001; Brigo and Chourdakis 2009). At the dealer's default, the reference curve is re-marked conditionally and the CDS revalued on it. A semi-analytic integral is checked against direct copula simulation (agreement within Monte Carlo error at every correlation tested).

![CVA by correlation](charts/11_cva_wrong_way.png)

Buying protection on a 200bp name from a weak (150bp) dealer costs 3bp running with independent defaults, but 16bp at 50% correlation and 29bp at 90%: that is wrong-way risk. With a strong (50bp) dealer, CVA peaks near 70% correlation and then falls, because at very high correlation the riskier reference entity almost always defaults first, so the dealer rarely gets the chance to fail while owing.

## 13. Single-name CDS options

[`creditengine/cds_option.py`](creditengine/cds_option.py) prices knockout payer and receiver options on a single-name CDS with Black's formula on the forward par spread, with the forward protection and forward risky annuity taken from the ISDA engine. Non-knockout payers add the front-end protection. Tests cover put-call parity, the zero-vol limit, implied-vol round trips, and agreement with QuantLib's `BlackCdsOptionEngine` (forward spreads within 0.5bp, premiums within 2% or one vol point across strikes, vols and hazard levels; the residual is ISDA-exact vs QuantLib midpoint underlying).

## 14. Adjoint (AAD) risk with JAX

[`creditengine/aad.py`](creditengine/aad.py) re-expresses the ISDA legs as a pure JAX function of the hazard rates (same exact integrals; the PV matches the engine to 1e-16). One reverse pass gives the derivative to every hazard node, and **bucketed CS01 to the quoted par spreads** follows from the implicit-function theorem through the bootstrap, instead of one full re-bootstrap per tenor. Results match central finite differences to 1e-6. A whole book is padded to common shapes and evaluated in one compiled, vectorised call: on a 1,000-trade, 6-tenor book, a warm AAD pass takes 0.8s against 2.4s for bump-and-reprice (with a one-off ~2s compile), and gives exact rather than finite-difference derivatives.

## 15. Real CDX trades from the DTCC public tape

Every US swap trade is reported to a swap data repository and published, anonymised, the same day. [`pipeline/dtcc.py`](pipeline/dtcc.py) downloads DTCC's daily cumulative credit report each weekday, keeps live new trades (errors, corrections and cancellations removed), selects the on-the-run 5y CDX IG and HY contracts, and stores the notional-weighted traded level, range, trade count and notional in [`data/cdx_daily.csv`](data/cdx_daily.csv), plus index-option flow by strike.

**Intraday, trade by trade.** DTCC also publishes the same tape during the day as small slice files every ~20 seconds (about 1,000 credit slices a day), listed in the dashboard's public `Slice.json`. `python pipeline/dtcc.py intraday` pulls the day's slices (cached, 16 at a time), runs them through the same cleaning and contract selection, and writes the last trade, open, range, change on the prior day and a 15-minute notional-weighted series for CDX IG and HY to `data/cdx_intraday.json`; the live workflow refreshes it every 15 minutes in US hours. A test splits a real day's report into slices and checks the intraday path finds exactly the trades the end-of-day report does.

**The engine checked against real trades.** Each IG trade reports its quoted spread *and* the cash that changed hands. The engine discounts on a **SOFR OIS curve built from the same day's reported SOFR swaps** (the RATES report: spot-starting USD SOFR OIS trades, median par rate per tenor, about 21 tenors a day from 1 month to 40 years; [`creditengine.live.sofr_curve`](creditengine/live.py)). On that curve, the settlement cash the engine computes from each trade's spread matches the reported cash within a **median 0.009bp of notional on 7 December 2026** (200 trades), and a median 0.12bp across 249 days of 2026, with 84% of days under 0.25bp. The worst days are those with a thin SOFR swap tape (31 December 2025: 9 swap trades across 6 tenors, against about 650 on a typical day). A New York holiday calendar was tested as an explanation and rejected: it left the median unchanged (0.114bp) and near holidays the ISDA weekends-only calendar matched reported cash slightly better (0.105bp vs 0.117bp), so the engine keeps the standard model's calendar; `dates.use_calendar("usny")` remains available ([`research/cdx_cash_check.py`](research/cdx_cash_check.py)). On a Treasury curve the same check was 0.88bp, so the remaining gap was the discount curve. HY trades in price; the tape's decimal price field turned out to be price / 10,000, which the reported cash confirms exactly. Tests in `tests/test_dtcc.py` run on real rows from that day.

| 7 Dec 2026 | Avg level | Trades | Notional |
|---|---|---|---|
| CDX IG 5y (Dec-31) | 60.0bp | 373 | $28.8bn |
| CDX HY 5y (Dec-31) | 105.16 (370.6bp) | 318 | $5.8bn |

**Trade 1's frozen rules still run on the registered OAS proxies**; [`research/trade1_cdx_shadow.py`](research/trade1_cdx_shadow.py) adds a second set of marks for the same positions at real traded CDX levels, so the cost of the proxy is visible.

## 16. How CDX actually trades: a year of the public tape

[`research/cdx_microstructure.py`](research/cdx_microstructure.py) runs on every CDX IG and HY index trade reported between 9 December 2025 and 7 December 2026 (196,000 trades, 250 report days, stored per trade in [`data/cdx_trades/`](data/cdx_trades)).

| On-the-run 5y | Median trades/day | Median notional/day | Trade size p10 / median / p90 | Block trades |
|---|---|---|---|---|
| CDX IG | 321 | $28.5bn | $10m / $50m / $250m | 17% |
| CDX HY | 327 | $6.9bn | $3m / $15m / $50m | 17% |

* **When it trades.** 53% of same-day notional trades between 8am and noon New York time, with a second peak into the 3pm close.
* **The roll.** Each March and September a new series becomes on-the-run. Across the four 2026 rolls, the new series took over 80% of volume within three to five trading days. The new IG series traded **4.4bp (March) and 6.8bp (September)** wider than the old one, the price of six more months of maturity on an upward-sloping credit curve; the new HY series traded 0.42 and 0.02 points lower.
* **Data caveats.** Days are DTCC report days (late reports are counted on their report day and excluded from the timing statistics), notionals above the dissemination cap are counted at the cap, and roll dates are the first day the new series is the most traded.

![CDX microstructure](charts/12_cdx_microstructure.png)

## 17. Implied volatility from real CDX option trades

The tape reports each index option's strike, expiry and premium, but not reliably whether it is a payer or a receiver. [`pipeline/dtcc.py`](pipeline/dtcc.py) prices each one with the Pedersen model ([`index.pedersen_pricer`](creditengine/index.py), refactored so an implied-vol solve costs milliseconds), solves for both types, and keeps a trade only if exactly one type can produce its premium at a volatility between 5% and 300%. A test checks that model-generated payer and receiver premiums are mapped back to the right type and vol.

Over the year, 3,493 option trades have a well-defined implied vol:

* **At-the-money vol** (strikes within 5% of the index, expiry under 4 months): median **35% for IG** (middle 80% of days: 28-46%) and **30% for HY** (23-45%), with both spiking near 50% in the March-April 2026 risk-off.
* **Skew.** Vol rises steeply with strike: out-of-the-money payers (protection against widening) trade at 60-80% vol 30-40% above the forward, the shape credit option desks quote.
* **Flow.** 79% of IG and 82% of HY identifiable trades are payers: the market mostly buys protection through options.

![CDX implied vols](charts/13_cdx_vols.png)

## 18. Single-name CDS curves from real trades

Single-name CDS are security-based swaps, reported to the SEC, and DTCC publishes them too, naming the reference entity. [`pipeline/dtcc.py`](pipeline/dtcc.py) keeps every USD single-name trade at a standard coupon (100bp or 500bp) and normalises entity names ("Alphabet Inc." and "ALPHABET INC" are one name). [`research/single_name_curves.py`](research/single_name_curves.py) then turns a year of them into curves.

* **The data problem.** About two-thirds of trades report only the cash paid at settlement, unsigned, so the spread has two candidates: the protection buyer paid the cash, or received it. Both are solved through the ISDA engine (cached in `data/sn_candidates.csv.gz`). Often only one is economically possible (a negative spread otherwise) and it is used directly; otherwise the candidate is chosen against reported-spread or unambiguous prints on the same name, within 1.5 years of maturity and 10 report days, and only if it is clearly nearer. Anything else is dropped, as are prints more than three robust standard deviations from the name's local level (mis-keyed quotes). Names where reported and cash-implied spreads still disagree by more than 25% are flagged and not bootstrapped.
* **Result.** 24,400 usable trades on the 25 most-traded names (December 2025 to December 2026), 62% of them recovered from cash. Latest 5y levels include Brazil 141bp, Mexico 97bp, Turkey 297bp, Egypt 364bp, Pemex 295bp, Oracle 364bp (from about 150bp at the start of 2026), Broadcom 179bp, Amazon 91bp, Alphabet 91bp and CoreWeave 1,224bp. Where three or more tenors trade, the curve is bootstrapped into an ISDA hazard curve on the SOFR curve (e.g. Oracle's implied 5y default probability is 27% at 40% recovery). Argentina and Whirlpool are flagged: their reported and cash-implied levels disagree.
* **Tests** check the name normalisation, parsing on real rows, and that a tight and a wide name's cash trades are mapped back to the right spread.

![Single-name curves](charts/14_single_name_curves.png)

The synthetic single-name example in section 2 is kept because it is reproducible and exercises every risk measure; this section is the same machinery on real names.

## 19. US swap spreads from the public tape

The SOFR curve the engine discounts on is built each day from DTCC-reported USD SOFR OIS swaps. Set against Treasury yields, the same rates give the swap spread: the SOFR par swap rate minus the Treasury constant-maturity yield at the same tenor, quoted as the market quotes it (the two rates simply subtracted). [`research/swap_spreads.py`](research/swap_spreads.py) builds the daily series for 2y, 5y, 10y and 30y, dropping any tenor-day with fewer than 5 reported swaps.

* **Result (December 2025 to December 2026, 237 days).** Spreads are negative across the curve and most negative at the long end: medians of -16bp (2y), -29bp (5y), -41bp (10y) and -72bp (30y). They fell sharply in March 2026 (became more negative), the 30y going from about -63bp in late January to -81bp, when leveraged Treasury trades were reported to be unwinding, and have since retraced to about -64bp.
* **Why it matters.** Negative spreads reflect dealers' balance-sheet cost of holding Treasuries and heavy supply. Relative-value funds trade them by buying Treasuries and paying fixed on swaps, the trade that was forced to unwind in April 2025.
* **Caveat.** The swap rate is the median of the day's reported trades, while the Treasury yield is an end-of-day fixing, so day-to-day moves are noisy (standard deviation 2.5 to 5bp a day); the chart shows a 5-day median. Levels and trends are the robust part.

![Swap spreads](charts/15_swap_spreads.png)

## 20. Bonds against CDS for the big AI borrowers

Do the bond and CDS markets agree on the credit risk of companies borrowing heavily for AI? `research/bond_cds_basis.py`
compares 5-year CDS from real trades with the spread on similar-maturity bonds, using funds' month-end valuations
from SEC Form N-PORT (December 2025 to July 2026).

| July 2026 | 5y CDS (bp) | Bond spread (bp) | CDS minus bonds | Months CDS was higher |
|---|---|---|---|---|
| Oracle | 210 | 186 | +23 | 7 of 8 |
| Broadcom | 89 | 100 | -11 | 0 of 5 |
| Amazon | 62 | 79 | -17 | 0 of 5 |
| Alphabet | 62 | 66 | -4 | 0 of 1 |

Oracle is the only one where protection cost more than the bonds implied. One possible reason is that its CDS is
used as a general hedge against AI spending, but this data can't prove that.

Limits: bond prices are fund valuations, not trades. CDS is a 15-day median and bonds are month-end, so fast moves
distort the gap. There is no adjustment for funding or liquidity, months with fewer than three CDS trades are
dropped, and CoreWeave is missing because its CDS trades can only
be resolved from October 2026, after the bond data ends. It is a measurement, not a tested trade.

## Data

**What is shared here:** the DTCC public swap tape, Treasury yields and SOFR (through FRED), the Federal Reserve's Gilchrist-Zakrajsek spread, and other US government series.

**What is not:** ICE BofA index spreads, Moody's yields, Cboe volatility indices and Tiingo ETF prices. Their terms allow use but not republishing. The studies in sections 7 to 9, the equity-credit test and Trades 1 and 3 use them, so rerunning those needs your own free keys: set `FRED_API_KEY` and `TIINGO_TOKEN`, then run `python pipeline/fetch.py daily`. The files land in `data/private/`, which git ignores. Everything else, including the pricing engine, its tests and the live site's CDX pricing, runs without them. FRED serves only the last three years of ICE data.

Sections 6–11 and 15–18 use real data. The CDX constituents' own curves are not on any free source (the tape has single names for the most-traded entities only, section 18), so the index, tranche and simulation examples in sections 2–5 run on a **seeded synthetic market**, labelled as such:
- 125 names with log-normally dispersed spreads around a CDX-IG-like level;
- IG-shaped curves;
- a USD swap curve;
- a regime-mixture tranche market.

Every function takes real quotes in the same format. The ISDA validation above uses real published Markit and ISDA data.

## Run it

```bash
pip install -e ".[test]"
pytest -q                      # 187 tests, ~1 min
python scripts/run_all.py      # every number and chart above, ~6 min
```

## References

- ISDA CDS Standard Model, v1.8.x (cdsmodel.com); Markit, *CDS Standard Model* documentation
- O'Kane, D. (2008), *Modelling Single-name and Multi-name Credit Derivatives*, Wiley
- Pedersen, C. (2003), *Valuation of Portfolio Credit Default Swaptions*, Lehman Brothers
- Andersen, L., Sidenius, J., Basu, S. (2003), "All your hedges in one basket", *Risk*
- Li, D. (2000), "On default correlation: a copula function approach", *Journal of Fixed Income*
- White, R. (2013), *The Pricing and Risk Management of Credit Default Swaps, with a Focus on the ISDA Model*, OpenGamma
- Merton, R. (1974), "On the pricing of corporate debt", *Journal of Finance*
- Finger, C. et al. (2002), *CreditGrades Technical Document*, RiskMetrics Group
- Gilchrist, S., Zakrajsek, E. (2012), "Credit spreads and business cycle fluctuations", *American Economic Review*
- Hull, J., White, A. (2001), "Valuing credit default swaps II: modeling default correlations", *Journal of Derivatives*
- Hull, J., White, A. (2003), "The valuation of credit default swap options", *Journal of Derivatives*
- Brigo, D., Chourdakis, K. (2009), "Counterparty risk for credit default swaps", *International Journal of Theoretical and Applied Finance*
- Giles, M., Glasserman, P. (2006), "Smoking adjoints: fast Monte Carlo Greeks", *Risk*
