# Pre-registration 3: a literature sweep

Committed after Studies 1 and 2, and **before** downloading the new signal
data (VIX term structure, financial-conditions, macro, oil, dollar and excess
bond premium series) and the fresh test ETFs listed below.

This is deliberately broad: 18 published or well-motivated predictors plus
one ensemble. Breadth raises the chance of a lucky winner, so every
statistic is deflated for **all trials across the three studies**, and the
pass bar is set on instruments not yet seen.

## Common rules (unchanged from Studies 1–2)

* The target is the duration-hedged credit excess return, with beta from a trailing 252-day regression, lagged.
* Positions are **carry-preserving**: each signal maps to a multiplier in [0, 2] on the always-long position, then the 10% vol target (63-day) and the 2× gross cap apply.
* Mappings: z-scores use `clip(1 + z/2, 0, 2)`, oriented so that positive z means "good for credit"; binary rules give 0 or 1.
* Execution: decide at the close of *t*, trade at the close of *t+1*, earn from *t+2*.
* Rebalancing is weekly (Fridays), except S15 and S16, which are daily or calendar rules and rebalance daily. Costs are 3bp per unit turnover.

**Publication lags**, conservative and applied before use:
* daily FRED series: 1 trading day;
* the weekly series (NFCI, STLFSI4, jobless claims) and the trade-weighted dollar: 6 trading days;
* the monthly excess bond premium: 30 trading days.

## Signals

| # | Signal (positive = more credit) | Source / rationale |
|---|---|---|
| S01 | 1-month time-series momentum of the hedged excess return (sign; 1 or 0) | Moskowitz, Ooi & Pedersen (2012) |
| S02 | 3-month time-series momentum (sign) | Moskowitz, Ooi & Pedersen (2012); Jostova et al. (2013) |
| S03 | SPY 3-month return z (252-day) | Momentum spillover, Haesen, Houweling & van Zundert (2017) |
| S04 | SPY above its 200-day average (1 or 0) | Faber (2007) trend filter |
| S05 | Expanding median of VIX ÷ VIX, capped at 2 | Risk rises faster than reward in stress (Moreira & Muir 2017, VIX version) |
| S06 | VIX ÷ VIX3M < 1, i.e. contango (1 or 0) | Johnson (2017), VIX term structure and risk premia |
| S07 | Moody's Baa − Aaa default spread z (756-day): wide means more | Fama & French (1989) |
| S08 | Term spread (10y − 3m) z (756-day): steep means more | Fama & French (1989); Estrella & Mishkin (1998) |
| S09 | −4-week change in Chicago Fed NFCI (loosening means more), z over 156 weeks | Financial-conditions momentum |
| S10 | −St. Louis Fed Financial Stress Index (STLFSI4) z, 156 weeks | Low stress favours carry |
| S11 | −(4-week average of jobless claims ÷ 26-week average − 1), z | Macro momentum (Brooks 2017) |
| S12 | WTI oil 3-month return z (252-day) | Energy weight in HY; 2015–16 |
| S13 | −Trade-weighted dollar 3-month return z | A weaker dollar eases global credit |
| S14 | Excess bond premium z (60-month): high EBP (cheap risk) means more | Gilchrist & Zakrajšek (2012) |
| S15 | −5-day hedged excess return z (252-day), short-term reversal, daily | ETF liquidity provision (Ben-David, Franzoni & Moussawi 2018) |
| S16 | Halloween effect: 1 November–April, 0 May–October | Bouman & Jacobsen (2002) |
| S17 | Equity–credit catch-up over 5 days: −z of the 5-day residual vs SPY | Kwan (1996), short horizon |
| S18 | Equity–credit catch-up over 60 days: −z of the 60-day residual | Kwan (1996), long horizon |
| S19 | Ensemble: equal-weight average of S01–S18 multipliers | |

## Books and pools

* **Seen pool:** the six books from Studies 1–2 (HYG, LQD, JNK, ANGL, BKLN and EMB, with their hedges), equal-weighted.
* **Fresh pool**, downloaded after this commit:

  | Credit ETF | Hedge |
  |---|---|
  | VCIT (IG intermediate) | IEF |
  | VCSH (IG short) | SHY |
  | SJNK (short-duration HY) | SHY |
  | FALN (fallen angels) | IEI |
  | SRLN (senior loans) | SHY |
  | PCY (EM sovereign) | IEF |
  | EMHY (EM HY) | IEI |

  Equal-weighted on common dates. These overlap economically with the seen books, so the fresh pool is a fresh *sample path of instruments*, not an independent economy. The live forward log remains the only truly out-of-sample test.

## Trials and pass criteria

Trials: 19 signals × 2 pools = 38, plus 18 (Study 1) and 25 (Study 2), so **81 trials**.

A signal **passes** only if all four hold:
1. On the fresh pool, its Sharpe > the always-long benchmark's Sharpe.
2. Its fresh-pool deflated Sharpe (81 trials) ≥ 0.95.
3. The fresh-pool paired stationary-bootstrap 95% CI of the Sharpe difference excludes zero.
4. On the seen pool, its Sharpe > the benchmark's.

Every signal's results are published, pass or fail.
