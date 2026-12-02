# Pre-registration: systematic credit timing

Written and committed **before the ETF price history was downloaded** (the git
history shows this file landing before `data/etf_daily.csv`). Nothing below is
changed after the data is seen. Any later change is a new, separately labelled
study.

## Question

Can a small set of published, economically motivated signals time
**duration-hedged credit exposure**, net of costs, out of sample, and do so
**better than simply being long credit all the time**?

## Instruments and returns

| Book | Credit leg | Rates hedge |
|---|---|---|
| HY (primary) | HYG | IEI (3–7y Treasuries) |
| IG (secondary) | LQD | IEF (7–10y Treasuries) |
| HY robustness | JNK | IEI |

* Daily total returns from Tiingo adjusted closes.
* Hedged excess return: `r_credit - beta * r_hedge`. Beta comes from a trailing 252-day regression of credit on hedge returns, lagged one day, so it is never estimated with the day it is applied to.
* Sample: from 252 days after the later of the two ETFs' inception dates.

## Signals (fixed, no parameters tuned)

All are computed from data up to the close of day *t*. The position is taken at the close of *t+1* and earns returns from *t+1* to *t+2*. That full day of lag is deliberately conservative.

1. **Equity momentum (spillover).** 20-day SPY return, divided by its trailing 252-day standard deviation of 20-day returns. Stock returns lead corporate bond returns (Kwan 1996; Haesen, Houweling & van Zundert 2017).
2. **Credit momentum.** 60-day cumulative hedged excess return of the book, divided by its trailing 252-day standard deviation of 60-day sums.
3. **Volatility regime.** −(VIX − trailing 252-day mean) / trailing 252-day standard deviation. Calm markets favour carry.
4. **Value.** Moody's Baa yield minus the 10y Treasury yield, z-scored over a trailing 756 days. Wide spreads favour being long.

Each signal is clipped to [−2, 2]. The **combined signal** is the equal-weight average of the four, clipped to [−1, 1].

## Positioning, costs

* Position = signal × (10% / trailing 63-day annualised vol of the hedged excess return), capped at 2× gross.
* Rebalanced weekly (Fridays). Between rebalances the position is held.
* Costs: 3bp per unit of turnover (credit ETF half-spread, impact and the hedge leg). Short credit positions also pay 50bp a year borrow.
* **Benchmark:** constant long position at the same 10% vol target, rebalanced weekly with the same costs. This is "just be long credit carry".

## Periods

* **Development:** start to 2019-12-31.
* **Validation:** 2020-01-01 to 2023-12-31.
* **Holdout:** 2024-01-01 to the latest data. It is reported once, as is.

Nothing is fitted, so the split exists to show stability across regimes, not to tune.

## Trials and statistics

There are 6 strategies per book (4 single signals, combined, benchmark) and 3 books, so **18 trials**.

Statistics reported:
* annualised Sharpe;
* deflated Sharpe ratio (Bailey & López de Prado 2014), deflating for 18 trials with the cross-trial Sharpe variance;
* stationary-bootstrap 95% confidence interval for the Sharpe difference against the benchmark;
* max drawdown, turnover and hit rate.

## Pass criteria (all must hold for the primary HY combined strategy)

1. Net Sharpe > 0 in each of development, validation and holdout.
2. Holdout net Sharpe > holdout benchmark Sharpe.
3. Full-sample deflated Sharpe ratio ≥ 0.95.
4. The bootstrap 95% CI of (strategy − benchmark) Sharpe over the full sample excludes zero.

If any criterion fails, the write-up says **"no robust edge"** and reports the numbers anyway.

## Live forward test

From the first run after this file is committed, the pipeline publishes each day's combined HY signal and position. Each record is hash-chained (SHA-256 of the record plus the previous hash), so the forward record can't be edited afterwards. This is the only truly out-of-sample evidence; it starts at zero and accumulates.
