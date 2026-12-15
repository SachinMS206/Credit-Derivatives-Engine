# Trade 3: single-B vs BB high-yield decompression (pre-registered)

**Registered:** 15 December 2026, before the entry observation exists.
**Author:** Sachin Misra-Sharp. Paper trade, no capital at risk.
**Status and P&L:** updated automatically each weekday by `research/trades_2_3.py` → `research/trade_3.json` and the [live dashboard](https://sachinms206.github.io/Credit-Derivatives-Engine/).

The parameters below are frozen. Their SHA-256 is recorded in `research/trade_3_params.json` and checked on every run.

## Thesis

Stress in US credit has been concentrated in the weakest borrowers: CCC OAS was about 1,380bp and single-B about 417bp on 10 December 2026, while BB was 227bp. Measured as the beta-adjusted residual

`Y = B OAS − 1.33 × BB OAS`  (bp; 1.33 = slope of 5-day B on BB OAS changes, 3 years to 10 Dec 2026)

Y was **+115bp on 10 December 2026**, against a 3-year median of +67bp and standard deviation of 15bp.

The view is that single-B has further to go. Leveraged-loan prices, private-credit (BDC) redemption limits and a rising excess bond premium point to refinancing stress that sits mostly in B and CCC credits rather than BB. Single-B is the largest rating bucket where that stress meets index-eligible bonds.

**This is not a statistical edge.** Y is already at the 99.7th percentile of its 3-year range, and over those 3 years 20-day changes in Y showed no meaningful continuation (correlation with the next 20 days: −0.05). Extreme readings can mean-revert sharply. The trade is a fundamental view with a tight stop.

**Relation to Trade 1.** Trade 1 (beta-neutral long HY vs IG) loses if high yield keeps underperforming; this trade gains if the weakest part of high yield keeps underperforming. The two are partly offsetting and are reported separately; neither is a hedge of the other, and Trade 1's rules are unchanged.

## Position (cash OAS proxies)

| Leg | Direction | Notional |
|---|---|---:|
| Single-B high yield (ICE BofA B index proxy) | **Short risk** (buy protection) | $10,000,000 |
| BB high yield (ICE BofA BB index proxy) | **Long risk** (sell protection) | 1.33 × $10,000,000 |

Both legs use a fixed spread duration of 3.5 years. P&L ≈ $10m × 3.5 × ΔY / 10,000 (about **$3,500 per bp of Y**), plus net carry (receive BB spread on the long leg, pay B spread on the short leg, both fixed at entry, Act/360).

## Rules

* **Entry:** first observation dated **on or after 16 December 2026** with B and BB OAS published. Void if Y at entry is below **+85bp** (z < 1.2: the decompression has already reversed).
* **Target:** Y ≥ **entry + 30bp**.
* **Stop:** Y ≤ **entry − 15bp** (one standard deviation against).
* **Time stop:** close after **60 trading days** if neither is hit.

## Risks and what would make this wrong

* **Mean reversion from an extreme.** A relief rally in risk assets usually tightens B faster than BB. This is the main risk.
* **Unstable beta.** B-on-BB beta rises in stress, so the 1.33 hedge ratio may under-hedge the BB leg.
* **Proxy risk.** Cash index OAS stand in for tradable instruments; index composition changes (fallen angels entering BB, downgrades into CCC) move the series without any trade.

No claim of edge is made.
