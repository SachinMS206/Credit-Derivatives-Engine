# Pre-registration 2: can anything beat holding hedged credit?

Committed after Study 1 (which found **no robust edge** for timing signals) and
**before** downloading the three fresh instruments below. Study 1's results
are known, so this study treats HY and IG as *seen* data. The honest test is
on instruments nobody has looked at, and on the live forward record.

## Why these strategies

Study 1 showed the hedged credit premium is mostly earned in calm periods,
and that shorting it is expensive. So every candidate here keeps the carry
and changes *how much* is held, rather than flipping short. Each has a
published economic rationale. Parameters are fixed below and not tuned.

| # | Strategy | Rule (position before the 10% vol target, cap 2×) | Rationale |
|---|---|---|---|
| A | Long/flat trend | 1 if the trailing 252-day hedged excess return > 0, else 0 | Time-series momentum in credit (Moskowitz, Ooi & Pedersen 2012) |
| B | Volatility-managed carry | Expanding-window median of 21-day realised variance ÷ current 21-day variance, capped at 2 | Volatility timing (Moreira & Muir 2017): risk rises faster than reward in stress |
| C | Turn-of-month | 1 on the last 3 and first 3 trading days of each month, else 0 | Month-end index rebalancing and coupon reinvestment flows into credit funds |
| D | Equity–credit catch-up | Residual of hedged credit vs SPY returns (trailing 252-day regression); 20-day sum z-scored over 252 days; position = clip(1 − z/2, 0, 2) | Credit lags equity news (Kwan 1996); underperformance vs equity tends to close |
| E | Ensemble | Equal-weight average of A–D positions | Diversification across mechanisms |

Execution, costs and the vol target are identical to Study 1:
* decide at the close of *t*, trade at the close of *t+1*, earn from *t+2*;
* weekly rebalancing on Fridays, *except C*, which must trade on its dates and so rebalances daily (costs charged on every change);
* 3bp per unit turnover, 50bp a year borrow on shorts (none of A–E go short).

The benchmark is the always-long hedged position from Study 1.

## Books

* **Seen (in-sample):** HY (HYG vs IEI), IG (LQD vs IEF).
* **Fresh (the real test, never examined):**
  * ANGL (fallen angels) vs IEI;
  * BKLN (leveraged loans, floating rate) vs SHY;
  * EMB (EM USD sovereigns) vs IEF.

## Statistics and pass criteria

Trials: 5 strategies × 5 books = 25, plus Study 1's 18, so **43 trials** for the deflated Sharpe.

A strategy **passes** only if, **on the three fresh books together** (equal-weight average of their daily returns):
1. its Sharpe exceeds the benchmark's Sharpe on the same books;
2. its deflated Sharpe (43 trials) ≥ 0.95;
3. the paired stationary-bootstrap 95% CI of (strategy − benchmark) Sharpe excludes zero;
4. its Sharpe minus the benchmark's is positive on HY and IG too, where they were seen but are still required to be consistent.

If no strategy passes, the answer is "no": holding hedged credit at a constant vol target is the strategy to beat, and this study failed to beat it.

## Forward test

Any strategy that passes is added to the hash-chained live log. Either way, the Study 1 signal keeps publishing.
