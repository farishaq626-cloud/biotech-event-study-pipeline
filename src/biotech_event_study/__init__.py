"""Synthetic-first tools for a leakage-aware biotech event study."""

from .contracts import EventRecord, ReleaseTiming
from .estimators import (
    EventEstimate,
    FactorModelFit,
    cumulative_abnormal_return,
    estimate_ff3_event,
    fit_ff3_model,
    market_adjusted,
)
from .factors import FactorObservation, FactorSnapshot, parse_ff3_daily_csv
from .market_data import (
    CoverageReport,
    MarketObservation,
    ReturnBasis,
    ReturnStatus,
    assess_event_coverage,
    load_standardised_market_csv,
)
from .multiverse import (
    AnalyticalSpecification,
    MultiverseEstimate,
    SpecificationSummary,
    build_integrity_audit,
    build_specification_manifest,
    run_multiverse,
    summarise_multiverse,
)

__all__ = [
    "EventEstimate",
    "EventRecord",
    "FactorModelFit",
    "FactorObservation",
    "FactorSnapshot",
    "CoverageReport",
    "AnalyticalSpecification",
    "MarketObservation",
    "MultiverseEstimate",
    "ReleaseTiming",
    "ReturnBasis",
    "ReturnStatus",
    "SpecificationSummary",
    "assess_event_coverage",
    "build_integrity_audit",
    "build_specification_manifest",
    "cumulative_abnormal_return",
    "estimate_ff3_event",
    "fit_ff3_model",
    "load_standardised_market_csv",
    "market_adjusted",
    "parse_ff3_daily_csv",
    "run_multiverse",
    "summarise_multiverse",
]
