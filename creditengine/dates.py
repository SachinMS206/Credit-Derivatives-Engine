"""Date utilities for credit derivatives.

Implements the pieces of the ISDA / Markit conventions the pricer needs:
a weekends-only business-day calendar, Following and Modified Following
adjustment, month arithmetic, and the standard CDS coupon schedule
(quarterly 20 Mar / Jun / Sep / Dec, "CDS2015" rule).
"""
from __future__ import annotations

import calendar
from dataclasses import dataclass
from datetime import date, timedelta

IMM_MONTHS = (3, 6, 9, 12)


def is_business_day(d: date) -> bool:
    """Weekends-only calendar, as used by the ISDA standard model."""
    return d.weekday() < 5


def following(d: date) -> date:
    while not is_business_day(d):
        d += timedelta(days=1)
    return d


def modified_following(d: date) -> date:
    adj = following(d)
    if adj.month != d.month:
        adj = d
        while not is_business_day(adj):
            adj -= timedelta(days=1)
    return adj


def add_business_days(d: date, n: int) -> date:
    step = 1 if n >= 0 else -1
    left = abs(n)
    while left:
        d += timedelta(days=step)
        if is_business_day(d):
            left -= 1
    return d


def add_months(d: date, n: int) -> date:
    """Add calendar months, clamping the day to the month end (no EOM roll)."""
    m = d.month - 1 + n
    y = d.year + m // 12
    m = m % 12 + 1
    return date(y, m, min(d.day, calendar.monthrange(y, m)[1]))


def yearfrac_act365(d0: date, d1: date) -> float:
    return (d1 - d0).days / 365.0


def yearfrac_act360(d0: date, d1: date) -> float:
    return (d1 - d0).days / 360.0


def yearfrac_30360(d0: date, d1: date) -> float:
    """30/360 Bond Basis (US)."""
    dd0, dd1 = min(d0.day, 30), d1.day
    if dd1 == 31 and dd0 == 30:
        dd1 = 30
    return (360 * (d1.year - d0.year) + 30 * (d1.month - d0.month) + (dd1 - dd0)) / 360.0


def imm_twentieth_on_or_before(d: date) -> date:
    """Latest unadjusted 20 Mar/Jun/Sep/Dec on or before d."""
    y, m = d.year, d.month
    while True:
        if m in IMM_MONTHS and date(y, m, 20) <= d:
            return date(y, m, 20)
        m -= 1
        if m == 0:
            m, y = 12, y - 1


def next_imm_twentieth(d: date) -> date:
    """First unadjusted 20 Mar/Jun/Sep/Dec strictly after d."""
    y, m = d.year, d.month
    while True:
        if m in IMM_MONTHS and date(y, m, 20) > d:
            return date(y, m, 20)
        m += 1
        if m == 13:
            m, y = 1, y + 1


def standard_maturity(trade_date: date, tenor_years: int) -> date:
    """Standard CDS maturity under the 2015 semi-annual roll.

    On-the-run maturities roll on 20 Mar and 20 Sep: a 5y contract traded
    between 20 Mar and 19 Sep matures on 20 Jun five years later, and one
    traded between 20 Sep and 19 Mar matures on 20 Dec.
    """
    y, m, d = trade_date.year, trade_date.month, trade_date.day
    if (m, d) >= (3, 20) and (m, d) < (9, 20):
        base = date(y, 6, 20)
    elif (m, d) >= (9, 20):
        base = date(y, 12, 20)
    else:
        base = date(y - 1, 12, 20)
    return date(base.year + tenor_years, base.month, 20)


@dataclass(frozen=True)
class Period:
    accrual_start: date
    accrual_end: date      # last period: the unadjusted maturity
    payment: date
    accrual: float         # ACT/360 year fraction (last period counts the end day)


def cds_schedule(trade_date: date, maturity: date) -> list[Period]:
    """Standard CDS premium schedule.

    The first accrual period starts on the latest *adjusted* coupon date on or
    before the step-in date (trade date + 1). Accrual dates are adjusted
    Following, except the final accrual end, which is the unadjusted maturity
    and is counted inclusively (one extra day of accrual).
    """
    stepin = trade_date + timedelta(days=1)
    start = imm_twentieth_on_or_before(stepin)
    while following(start) > stepin or start >= maturity:
        start = imm_twentieth_on_or_before(start - timedelta(days=1))
    raw = [start]
    while raw[-1] < maturity:
        raw.append(min(next_imm_twentieth(raw[-1]), maturity))
    periods = []
    for i in range(1, len(raw)):
        s = following(raw[i - 1])
        last = i == len(raw) - 1
        e = raw[i] if last else following(raw[i])
        acc = ((e - s).days + (1 if last else 0)) / 360.0
        periods.append(Period(s, e, following(raw[i]), acc))
    return periods
