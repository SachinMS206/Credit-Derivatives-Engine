# Trade 1: beta-neutral CDX HY vs IG compression (pre-registered)

**Registered:** 7 December 2026, before the entry observation exists.
**Author:** Sachin Misra-Sharp. Paper trade, no capital at risk.
**Status and P&L:** updated automatically each weekday by `research/trade_tracker.py` → `research/trade_1.json` and the [live dashboard](https://sachinms206.github.io/Credit-Derivatives-Engine/).

The parameters below are frozen. Their SHA-256 is recorded in `research/trade_1_params.json` and checked by the tracker on every run, so the rules cannot be changed after entry without the tracker failing.

## Thesis

High yield underperformed investment grade by more than its usual beta during the late-November 2026 risk-off move (VIX closed at 35.9 on 20 November). Measured as the beta-adjusted residual

`X = HY OAS − 3.67 × IG OAS`  (bp; 3.67 = slope of 5-day HY on IG OAS changes, 3 years to 3 Dec 2026)

X stood at **+6.7bp on 3 December 2026**, against a 3-year median of −13.6bp and standard deviation of 14.5bp (92nd percentile, z ≈ +1.4). The residual mean-reverts with an estimated half-life of about 13 trading days, and the volatility that drove the widening has since faded (VIX 18.5 on 3 December).

The trade expresses a view that HY retraces its excess widening **relative to IG**, without taking an outright view on credit direction.

## Position (5-year on-the-run CDX, standard coupons)

| Leg | Direction | Coupon | Notional |
|---|---|---:|---:|
| CDX HY 5y | **Sell protection** (long risk) | 500bp | $10,000,000 |
| CDX IG 5y | **Buy protection** (short risk) | 100bp | sized at entry so IG CS01 = 3.67 × HY CS01 |

CS01s are computed by this repository's ISDA Standard Model engine at the entry date, from the Treasury curve bootstrapped that day and a flat hazard rate implied by each quoted spread. At current levels the IG notional is roughly $32m. Maturity is the standard 5-year date from the entry date and is held fixed (no roll).

Beta-weighting makes the position approximately neutral to a parallel credit move: its P&L is driven by `ΔX`, at about **−(HY CS01) per bp of X**, plus net carry (receive 500bp on HY, pay 100bp on IG).

## Rules

* **Entry:** first ICE BofA OAS observation dated **on or after 7 December 2026**. The trade is void if X at entry is below **−6.4bp** (z < 0.5: the signal has already gone).
* **Target:** X ≤ **−13.6bp** (3-year median). Close at that day's levels.
* **Stop:** X ≥ **X_entry + 14.5bp** (one standard deviation against).
* **Time stop:** close after **60 trading days** if neither is hit.
* **Marking:** each leg repriced daily through the engine (quoted spread → upfront at its standard coupon), plus coupon accrual on an Act/360 basis. Defaults inside the index are not modelled.

## Risks and what would make this wrong

* **Renewed stress.** If the November move was the start of a broader deterioration, HY keeps underperforming its beta and the stop is hit. This is the main risk and is why the stop is tight.
* **Unstable beta.** The 3.67 hedge ratio comes from 3 years of data; HY-IG beta rises in stress, which hurts this position exactly when spreads widen.
* **Proxy risk.** There is no free CDX feed, so quoted spreads are proxied by ICE BofA cash-bond OAS. Real CDX HY and IG trade with a basis to cash, so the dollar P&L is illustrative of the CS01 exposure, not of a dealer-executable trade.
* **Short history.** FRED carries only about 3 years of ICE OAS, so the "normal" level of X covers one regime.

No claim of edge is made. This is one pre-registered trade with stated rules, tracked to show how the pricer is used for sizing and risk, not a backtested strategy.
