"""Date utilities for credit derivatives.

Implements the pieces of the ISDA / Markit conventions the pricer needs:
business-day calendars, Following and Modified Following adjustment, month
arithmetic, and the standard CDS coupon schedule (quarterly 20 Mar / Jun /
Sep / Dec, "CDS2015" rule).

Two calendars: "weekends" (the ISDA Standard Model's own, and the default, so
the Markit reference values reproduce) and "usny" (New York banking days:
weekends plus US federal holidays with weekend observance), which real USD
trades settle on. Switch with ``use_calendar("usny")`` or, temporarily,
``with calendar_context("usny"): ...``.
"""
from __future__ import annotations

import calendar
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, timedelta
from functools import cache

IMM_MONTHS = (3, 6, 9, 12)
_CAL = "weekends"


def _nth_weekday(y: int, m: int, weekday: int, n: int) -> date:
    """n-th given weekday (Mon=0) of a month; n=-1 for the last."""
    if n > 0:
        d = date(y, m, 1)
        d += timedelta(days=(weekday - d.weekday()) % 7)
        return d + timedelta(weeks=n - 1)
    d = date(y, m, calendar.monthrange(y, m)[1])
    return d - timedelta(days=(d.weekday() - weekday) % 7)


def _observed(d: date) -> date:
    """Federal Reserve rule: a Sunday holiday is observed on Monday; a Saturday
    holiday is not moved (Fedwire stays open the Friday before)."""
    return d + timedelta(days=1) if d.weekday() == 6 else d


@cache
def us_federal_holidays(y: int) -> frozenset[date]:
    """New York banking (Federal Reserve / Fedwire) holidays on weekdays."""
    h = {
        _observed(date(y, 1, 1)),                 # New Year's Day
        _nth_weekday(y, 1, 0, 3),                 # Martin Luther King Jr. Day
        _nth_weekday(y, 2, 0, 3),                 # Washington's Birthday
        _nth_weekday(y, 5, 0, -1),                # Memorial Day
        _nth_weekday(y, 9, 0, 1),                 # Labor Day
        _nth_weekday(y, 10, 0, 2),                # Columbus Day
        _observed(date(y, 11, 11)),               # Veterans Day
        _nth_weekday(y, 11, 3, 4),                # Thanksgiving
        _observed(date(y, 12, 25)),               # Christmas
        _observed(date(y, 7, 4)),                 # Independence Day
    }
    if y >= 2022:
        h.add(_observed(date(y, 6, 19)))          # Juneteenth
    return frozenset(d for d in h if d.weekday() < 5)


def use_calendar(name: str) -> None:
    """Set the business-day calendar: "weekends" (ISDA standard model) or "usny"."""
    global _CAL
    if name not in ("weekends", "usny"):
        raise ValueError("calendar must be 'weekends' or 'usny'")
    _CAL = name


@contextmanager
def calendar_context(name: str) -> Iterator[None]:
    old = _CAL
    use_calendar(name)
    try:
        yield
    finally:
        use_calendar(old)


def is_business_day(d: date) -> bool:
    """Weekends-only by default (the ISDA standard model); New York holidays too under "usny"."""
    if d.weekday() >= 5:
        return False
    return _CAL == "weekends" or d not in us_federal_holidays(d.year)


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
