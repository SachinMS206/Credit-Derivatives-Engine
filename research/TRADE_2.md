# Trade 2: DV01-neutral US Treasury 2s10s steepener (pre-registered)

**Registered:** 15 December 2026, before the entry observation exists.
**Author:** Sachin Misra-Sharp. Paper trade, no capital at risk.
**Status and P&L:** updated automatically each weekday by `research/trades_2_3.py` → `research/trade_2.json` and the [live dashboard](https://sachinms206.github.io/Credit-Derivatives-Engine/).

The parameters below are frozen. Their SHA-256 is recorded in `research/trade_2_params.json` and checked on every run, so the rules cannot be changed after entry without the tracker failing.

## Thesis

The Treasury curve has bear-flattened as the Fed resumed hiking: the 2s10s spread (10y − 2y par yield) fell **17bp in a month to +15bp on 10 December 2026** (31st percentile of the 3 years to 10 December; median +35bp, standard deviation 35bp). At the same time the labour data are weakening (November payrolls were negative), so the front end is pricing hikes into a slowing economy.

The view: the flattening has run ahead of the data. Either the hiking path is trimmed (the 2y falls faster than the 10y: a bull steepener) or long-end supply and term premium reassert (a bear steepener). Both widen 2s10s. Over the same 3 years, 20-day changes in 2s10s were followed by partial reversals (correlation of a 20-day change with the next 20-day change: −0.14), which is weak but supportive evidence for fading the move.

Catalysts inside the holding window: the December payrolls report (early January), the January FOMC, and Treasury refunding and auction sizes.

## Position

| Leg | Direction | Notional |
|---|---|---:|
| 2y Treasury (par, entry-date coupon) | **Long** | sized at entry so its DV01 equals the 10y leg's |
| 10y Treasury (par, entry-date coupon) | **Short** | $10,000,000 |

Both legs are repo-financed at SOFR. DV01-neutral sizing makes the position approximately flat to a parallel move in yields; P&L is driven by the change in 2s10s at about **+(10y DV01) per bp of steepening**, plus net carry.

## Rules

* **Entry:** first observation dated **on or after 16 December 2026** with 2y, 10y and SOFR all published. The trade is void if 2s10s at entry is above **+40bp** (the move has already happened).
* **Target:** 2s10s ≥ **entry + 25bp**.
* **Stop:** 2s10s ≤ **entry − 12bp**.
* **Time stop:** close after **60 trading days** if neither is hit.
* **Marking:** each leg is a fixed-coupon bond (semi-annual coupon = its entry-date par yield, maturity fixed at entry) priced off that day's par yield of the same tenor; carry is coupon accrual minus SOFR financing on the entry price (Act/360). Roll-down along the curve is ignored.

## Risks and what would make this wrong

* **The Fed hikes more than priced.** Front-end yields rise faster than the long end and the curve keeps bear-flattening. This is the main risk and the reason for the tight stop.
* **Flight to quality.** A sharp risk-off move can rally the 10y more than the 2y (bull flattening) if the market stops pricing hikes only slowly.
* **Proxy and model risk.** Par yields from the Treasury curve stand in for traded on-the-run notes; there is no bid-offer, financing specialness or roll-down. The dollar P&L shows the DV01 exposure, not an executable result.

No claim of edge is made. This is a single pre-registered trade with stated rules.
