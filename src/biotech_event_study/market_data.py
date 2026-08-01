"""Provider-neutral market-data contracts and integrity checks.

Provider extracts are normalised outside version control. The public pipeline
consumes only the schema defined here, allowing a lawful data source to be used
without changing the statistical code.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from datetime import date
from enum import Enum
from pathlib import Path
from typing import Protocol, Sequence


class ReturnBasis(str, Enum):
    """How the primary daily total-return value was obtained."""

    PROVIDER_TOTAL_RETURN = "provider_total_return"
    ADJUSTED_CLOSE_DERIVED = "adjusted_close_derived"
    UNADJUSTED_PRICE = "unadjusted_price"


class ReturnStatus(str, Enum):
    """Provider-independent status of a daily return observation."""

    OBSERVED = "observed"
    MISSING = "missing"
    DELISTING = "delisting"
    PROVIDER_FLAGGED = "provider_flagged"


@dataclass(frozen=True)
class MarketObservation:
    """One normalised security/session observation.

    ``security_id`` must be a provider-stable identifier, not a ticker. Tickers
    are labels and can change through time.
    Returns are decimal simple returns: 0.02 means two percent.
    """

    provider: str
    snapshot_id: str
    source_record_id: str
    security_id: str
    ticker: str
    trading_date: date
    currency: str
    exchange: str
    close: float | None
    total_return: float | None
    price_return: float | None
    volume: float | None
    return_basis: ReturnBasis
    return_status: ReturnStatus

    def __post_init__(self) -> None:
        required = {
            "provider": self.provider,
            "snapshot_id": self.snapshot_id,
            "source_record_id": self.source_record_id,
            "security_id": self.security_id,
            "ticker": self.ticker,
            "currency": self.currency,
            "exchange": self.exchange,
        }
        for name, value in required.items():
            if not value.strip():
                raise ValueError(f"{name} must not be empty")
        if self.trading_date.weekday() >= 5:
            raise ValueError("trading_date must not be a weekend")
        _validate_optional_number("close", self.close, lower=0.0, strict=True)
        _validate_optional_number("total_return", self.total_return, lower=-1.0)
        _validate_optional_number("price_return", self.price_return, lower=-1.0)
        _validate_optional_number("volume", self.volume, lower=0.0)
        if self.return_status is ReturnStatus.MISSING and self.total_return is not None:
            raise ValueError("missing return_status requires total_return to be blank")
        if self.return_status in {ReturnStatus.OBSERVED, ReturnStatus.DELISTING}:
            if self.total_return is None:
                raise ValueError("observed or delisting rows require total_return")
        if (
            self.return_basis is ReturnBasis.UNADJUSTED_PRICE
            and self.total_return is not None
        ):
            raise ValueError("unadjusted_price cannot be labelled as total return")


@dataclass(frozen=True)
class CoverageReport:
    """Completeness of one security around one assigned event session."""

    security_id: str
    event_day: date
    event_day_present: bool
    estimation_rows_expected: int
    estimation_rows_observed: int
    event_rows_expected: int
    event_rows_observed: int
    missing_return_dates: tuple[date, ...]

    @property
    def complete(self) -> bool:
        return (
            self.event_day_present
            and self.estimation_rows_observed == self.estimation_rows_expected
            and self.event_rows_observed == self.event_rows_expected
        )


class MarketDataProvider(Protocol):
    """Boundary implemented by licensed or public-data adapters."""

    def fetch_daily(
        self, security_id: str, start: date, end: date
    ) -> Sequence[MarketObservation]:
        """Return normalised observations without exposing credentials."""


def combine_simple_returns(
    return_ex_delisting: float | None,
    delisting_return: float | None,
) -> float | None:
    """Combine ordinary and delisting simple returns without adding them.

    This helper is for provider schemas that expose the two components
    separately.  If both exist, wealth relatives are compounded.
    """

    for name, value in (
        ("return_ex_delisting", return_ex_delisting),
        ("delisting_return", delisting_return),
    ):
        _validate_optional_number(name, value, lower=-1.0)
    if return_ex_delisting is None:
        return delisting_return
    if delisting_return is None:
        return return_ex_delisting
    return (1.0 + return_ex_delisting) * (1.0 + delisting_return) - 1.0


def load_standardised_market_csv(path: str | Path) -> list[MarketObservation]:
    """Load the public contract format from a local CSV extract."""

    required_columns = {
        "provider",
        "snapshot_id",
        "source_record_id",
        "security_id",
        "ticker",
        "trading_date",
        "currency",
        "exchange",
        "close",
        "total_return",
        "price_return",
        "volume",
        "return_basis",
        "return_status",
    }
    observations: list[MarketObservation] = []
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = required_columns.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"market CSV missing columns: {sorted(missing)}")
        for row_number, row in enumerate(reader, start=2):
            try:
                observations.append(
                    MarketObservation(
                        provider=row["provider"],
                        snapshot_id=row["snapshot_id"],
                        source_record_id=row["source_record_id"],
                        security_id=row["security_id"],
                        ticker=row["ticker"],
                        trading_date=date.fromisoformat(row["trading_date"]),
                        currency=row["currency"],
                        exchange=row["exchange"],
                        close=_parse_optional_float(row["close"]),
                        total_return=_parse_optional_float(row["total_return"]),
                        price_return=_parse_optional_float(row["price_return"]),
                        volume=_parse_optional_float(row["volume"]),
                        return_basis=ReturnBasis(row["return_basis"]),
                        return_status=ReturnStatus(row["return_status"]),
                    )
                )
            except (TypeError, ValueError) as exc:
                raise ValueError(f"invalid market CSV row {row_number}: {exc}") from exc
    validate_market_panel(observations)
    return observations


def validate_market_panel(observations: Sequence[MarketObservation]) -> None:
    """Reject duplicates, mixed provenance, and out-of-order sessions."""

    if not observations:
        raise ValueError("market panel must not be empty")
    seen: set[tuple[str, str, str, date]] = set()
    last_date: dict[tuple[str, str, str], date] = {}
    provenance: dict[tuple[str, str], tuple[str, str, str]] = {}
    for observation in observations:
        key = (
            observation.provider,
            observation.snapshot_id,
            observation.security_id,
            observation.trading_date,
        )
        if key in seen:
            raise ValueError(f"duplicate market observation: {key}")
        seen.add(key)
        series = key[:3]
        previous = last_date.get(series)
        if previous is not None and observation.trading_date <= previous:
            raise ValueError(f"market observations are not strictly ordered: {series}")
        last_date[series] = observation.trading_date
        identity = (observation.provider, observation.security_id)
        current_provenance = (
            observation.snapshot_id,
            observation.currency,
            observation.exchange,
        )
        if identity in provenance and provenance[identity] != current_provenance:
            raise ValueError(f"mixed snapshot, currency, or exchange for {identity}")
        provenance[identity] = current_provenance


def assess_event_coverage(
    observations: Sequence[MarketObservation],
    security_id: str,
    event_day: date,
    estimation_window: tuple[int, int],
    event_window: tuple[int, int],
) -> CoverageReport:
    """Audit trading-session coverage using offsets, never calendar days."""

    validate_market_panel(observations)
    if estimation_window[0] > estimation_window[1] or estimation_window[1] >= 0:
        raise ValueError("estimation_window must be ordered and pre-event")
    if event_window[0] > event_window[1]:
        raise ValueError("event_window must be ordered")
    series = [row for row in observations if row.security_id == security_id]
    dates = [row.trading_date for row in series]
    expected_estimation = estimation_window[1] - estimation_window[0] + 1
    expected_event = event_window[1] - event_window[0] + 1
    if event_day not in dates:
        return CoverageReport(
            security_id=security_id,
            event_day=event_day,
            event_day_present=False,
            estimation_rows_expected=expected_estimation,
            estimation_rows_observed=0,
            event_rows_expected=expected_event,
            event_rows_observed=0,
            missing_return_dates=(),
        )
    event_index = dates.index(event_day)
    estimation_rows = _window_rows(series, event_index, estimation_window)
    event_rows = _window_rows(series, event_index, event_window)
    missing = tuple(
        row.trading_date
        for row in (*estimation_rows, *event_rows)
        if row.total_return is None
    )
    return CoverageReport(
        security_id=security_id,
        event_day=event_day,
        event_day_present=True,
        estimation_rows_expected=expected_estimation,
        estimation_rows_observed=sum(
            row.total_return is not None for row in estimation_rows
        ),
        event_rows_expected=expected_event,
        event_rows_observed=sum(row.total_return is not None for row in event_rows),
        missing_return_dates=missing,
    )


def _window_rows(
    series: Sequence[MarketObservation],
    event_index: int,
    window: tuple[int, int],
) -> list[MarketObservation]:
    rows: list[MarketObservation] = []
    for offset in range(window[0], window[1] + 1):
        index = event_index + offset
        if 0 <= index < len(series):
            rows.append(series[index])
    return rows


def _parse_optional_float(value: str) -> float | None:
    stripped = value.strip()
    return None if not stripped else float(stripped)


def _validate_optional_number(
    name: str,
    value: float | None,
    *,
    lower: float,
    strict: bool = False,
) -> None:
    if value is None:
        return
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    invalid = value <= lower if strict else value < lower
    if invalid:
        relation = "greater than" if strict else "at least"
        raise ValueError(f"{name} must be {relation} {lower}")
