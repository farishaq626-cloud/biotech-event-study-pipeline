"""Trading-day alignment rules for public disclosures."""

from __future__ import annotations

from datetime import date
from typing import Sequence

from .contracts import ReleaseTiming


def assign_event_day(
    disclosure_date: date,
    release_timing: ReleaseTiming,
    trading_days: Sequence[date],
) -> date:
    """Assign a disclosure to the first trading session able to absorb it."""

    ordered_days = sorted(set(trading_days))
    if not ordered_days:
        raise ValueError("trading_days must not be empty")
    same_day_allowed = release_timing in {
        ReleaseTiming.BEFORE_OPEN,
        ReleaseTiming.DURING_SESSION,
    }
    for trading_day in ordered_days:
        if same_day_allowed and trading_day >= disclosure_date:
            return trading_day
        if not same_day_allowed and trading_day > disclosure_date:
            return trading_day
    raise ValueError("no eligible trading day follows the disclosure")
