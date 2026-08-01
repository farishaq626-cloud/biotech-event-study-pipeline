"""Prespecified semi-synthetic event-study multiverse execution."""

from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import asdict, dataclass
from statistics import fmean, median, stdev
from typing import Sequence

from .estimators import (
    FactorModelFit,
    estimate_ff3_event,
    fit_ff3_model,
    market_adjusted,
)
from .factors import FactorObservation
from .simulation import (
    SimulatedReturn,
    SyntheticSecuritySpec,
    simulate_security_returns,
)


@dataclass(frozen=True)
class AnalyticalSpecification:
    specification_id: str
    event_window: tuple[int, int]
    estimation_window: tuple[int, int]
    expected_return_model: str
    timing_rule: str
    assigned_event_offset: int

    def canonical_dict(self) -> dict[str, object]:
        payload = asdict(self)
        payload["event_window"] = list(self.event_window)
        payload["estimation_window"] = list(self.estimation_window)
        return payload


@dataclass(frozen=True)
class MultiverseEstimate:
    specification_id: str
    replicate: int
    injected_effect: float
    idiosyncratic_sd: float
    estimated_car: float


@dataclass(frozen=True)
class SpecificationSummary:
    specification_id: str
    injected_effect: float
    idiosyncratic_sd: float
    replicates: int
    mean_estimate: float
    bias: float
    root_mean_squared_error: float
    estimate_standard_deviation: float
    estimate_q025: float
    estimate_median: float
    estimate_q975: float
    sign_recovery_rate: float | None

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def build_specification_manifest() -> tuple[AnalyticalSpecification, ...]:
    """Return the frozen 3 x 2 x 2 x 2 analytical design."""

    event_windows = ((0, 0), (0, 1), (-1, 1))
    estimation_windows = ((-250, -30), (-180, -20))
    models = ("market_adjusted", "fama_french_3_factor")
    timings = (
        ("exchange_session_aware", 0),
        ("naive_same_calendar_session", -1),
    )
    specifications: list[AnalyticalSpecification] = []
    for event_window in event_windows:
        for estimation_window in estimation_windows:
            for model in models:
                for timing_rule, assigned_offset in timings:
                    specifications.append(
                        AnalyticalSpecification(
                            specification_id=f"S{len(specifications) + 1:03d}",
                            event_window=event_window,
                            estimation_window=estimation_window,
                            expected_return_model=model,
                            timing_rule=timing_rule,
                            assigned_event_offset=assigned_offset,
                        )
                    )
    return tuple(specifications)


def specification_manifest_digest(
    specifications: Sequence[AnalyticalSpecification],
) -> str:
    payload = [specification.canonical_dict() for specification in specifications]
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def run_multiverse(
    factors: Sequence[FactorObservation],
    specifications: Sequence[AnalyticalSpecification],
    effect_sizes: Sequence[float],
    idiosyncratic_sds: Sequence[float],
    replicates: int,
    seed_root: int,
) -> tuple[MultiverseEstimate, ...]:
    """Execute paired known-truth scenarios using common random numbers."""

    _validate_run_inputs(
        factors, specifications, effect_sizes, idiosyncratic_sds, replicates
    )
    earliest_offset = min(
        specification.assigned_event_offset + specification.estimation_window[0]
        for specification in specifications
    )
    latest_offset = max(
        specification.assigned_event_offset + specification.event_window[1]
        for specification in specifications
    )
    first_event_index = -earliest_offset
    last_event_exclusive = len(factors) - latest_offset
    selector = random.Random(seed_root)
    estimates: list[MultiverseEstimate] = []
    for volatility_index, idiosyncratic_sd in enumerate(idiosyncratic_sds):
        for replicate in range(replicates):
            true_event_index = selector.randrange(
                first_event_index, last_event_exclusive
            )
            segment_start = true_event_index + earliest_offset
            segment_end = true_event_index + latest_offset + 1
            segment_factors = factors[segment_start:segment_end]
            security_seed = seed_root + volatility_index * 1_000_000 + replicate
            parameter_generator = random.Random(security_seed + 17)
            security_specification = SyntheticSecuritySpec(
                security_id=f"SYN-{volatility_index:02d}-{replicate:05d}",
                alpha_daily=parameter_generator.uniform(-0.0002, 0.0002),
                beta_market=parameter_generator.uniform(0.7, 1.5),
                beta_smb=parameter_generator.uniform(-0.4, 0.8),
                beta_hml=parameter_generator.uniform(-0.6, 0.6),
                idiosyncratic_sd=float(idiosyncratic_sd),
                seed=security_seed,
            )
            baseline_rows = simulate_security_returns(
                segment_factors, security_specification
            )
            row_by_index = {
                segment_start + index: row for index, row in enumerate(baseline_rows)
            }
            factor_fit_cache: dict[tuple[int, tuple[int, int]], FactorModelFit] = {}
            for specification in specifications:
                if specification.expected_return_model != "fama_french_3_factor":
                    continue
                cache_key = (
                    specification.assigned_event_offset,
                    specification.estimation_window,
                )
                if cache_key not in factor_fit_cache:
                    factor_fit_cache[cache_key] = _fit_specification_model(
                        factors=factors,
                        row_by_index=row_by_index,
                        true_event_index=true_event_index,
                        specification=specification,
                    )
            for effect in effect_sizes:
                for specification in specifications:
                    estimated_car = _estimate_specification(
                        factors=factors,
                        row_by_index=row_by_index,
                        true_event_index=true_event_index,
                        injected_effect=float(effect),
                        specification=specification,
                        factor_fit_cache=factor_fit_cache,
                    )
                    estimates.append(
                        MultiverseEstimate(
                            specification_id=specification.specification_id,
                            replicate=replicate,
                            injected_effect=float(effect),
                            idiosyncratic_sd=float(idiosyncratic_sd),
                            estimated_car=estimated_car,
                        )
                    )
    return tuple(estimates)


def summarise_multiverse(
    estimates: Sequence[MultiverseEstimate],
) -> tuple[SpecificationSummary, ...]:
    grouped: dict[tuple[str, float, float], list[float]] = {}
    for estimate in estimates:
        key = (
            estimate.specification_id,
            estimate.injected_effect,
            estimate.idiosyncratic_sd,
        )
        grouped.setdefault(key, []).append(estimate.estimated_car)
    summaries: list[SpecificationSummary] = []
    for key in sorted(grouped):
        specification_id, effect, volatility = key
        values = grouped[key]
        errors = [value - effect for value in values]
        signs = [
            math.copysign(1.0, value) == math.copysign(1.0, effect) for value in values
        ]
        summaries.append(
            SpecificationSummary(
                specification_id=specification_id,
                injected_effect=effect,
                idiosyncratic_sd=volatility,
                replicates=len(values),
                mean_estimate=fmean(values),
                bias=fmean(errors),
                root_mean_squared_error=math.sqrt(
                    fmean(error * error for error in errors)
                ),
                estimate_standard_deviation=stdev(values),
                estimate_q025=_quantile(values, 0.025),
                estimate_median=median(values),
                estimate_q975=_quantile(values, 0.975),
                sign_recovery_rate=fmean(signs) if effect != 0 else None,
            )
        )
    return tuple(summaries)


def build_integrity_audit(
    estimates: Sequence[MultiverseEstimate],
    summaries: Sequence[SpecificationSummary],
    specifications: Sequence[AnalyticalSpecification],
    effect_sizes: Sequence[float],
    idiosyncratic_sds: Sequence[float],
    replicates: int,
) -> dict[str, object]:
    expected_estimates = (
        len(specifications) * len(effect_sizes) * len(idiosyncratic_sds) * replicates
    )
    expected_summaries = (
        len(specifications) * len(effect_sizes) * len(idiosyncratic_sds)
    )
    keys = [
        (
            row.specification_id,
            row.injected_effect,
            row.idiosyncratic_sd,
            row.replicate,
        )
        for row in estimates
    ]
    checks = {
        "specification_count_is_24": len(specifications) == 24,
        "estimate_count_matches_design": len(estimates) == expected_estimates,
        "summary_count_matches_design": len(summaries) == expected_summaries,
        "estimate_keys_are_unique": len(keys) == len(set(keys)),
        "all_estimates_are_finite": all(
            math.isfinite(row.estimated_car) for row in estimates
        ),
        "all_replicate_counts_match": all(
            row.replicates == replicates for row in summaries
        ),
    }
    return {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "checks": checks,
        "specification_manifest_sha256": specification_manifest_digest(specifications),
        "specifications": len(specifications),
        "scenarios": len(effect_sizes) * len(idiosyncratic_sds),
        "replicates_per_scenario": replicates,
        "estimates_expected": expected_estimates,
        "estimates_observed": len(estimates),
        "summaries_expected": expected_summaries,
        "summaries_observed": len(summaries),
        "duplicate_estimate_keys": len(keys) - len(set(keys)),
        "clinical_event_returns_accessed": 0,
    }


def _fit_specification_model(
    factors: Sequence[FactorObservation],
    row_by_index: dict[int, SimulatedReturn],
    true_event_index: int,
    specification: AnalyticalSpecification,
) -> FactorModelFit:
    assigned_index = true_event_index + specification.assigned_event_offset
    start, end = specification.estimation_window
    indices = range(assigned_index + start, assigned_index + end + 1)
    training_factors = [factors[index] for index in indices]
    training_returns = [row_by_index[index].security_return for index in indices]
    return fit_ff3_model(training_returns, training_factors)


def _estimate_specification(
    factors: Sequence[FactorObservation],
    row_by_index: dict[int, SimulatedReturn],
    true_event_index: int,
    injected_effect: float,
    specification: AnalyticalSpecification,
    factor_fit_cache: dict[tuple[int, tuple[int, int]], FactorModelFit],
) -> float:
    assigned_index = true_event_index + specification.assigned_event_offset
    start, end = specification.event_window
    indices = list(range(assigned_index + start, assigned_index + end + 1))
    event_factors = [factors[index] for index in indices]
    security_returns = [
        row_by_index[index].security_return
        + (injected_effect if index == true_event_index else 0.0)
        for index in indices
    ]
    if specification.expected_return_model == "market_adjusted":
        market_returns = [
            factor.risk_free + factor.market_excess for factor in event_factors
        ]
        return sum(market_adjusted(security_returns, market_returns))
    if specification.expected_return_model == "fama_french_3_factor":
        fit = factor_fit_cache[
            (specification.assigned_event_offset, specification.estimation_window)
        ]
        return estimate_ff3_event(
            event_id="semi-synthetic-multiverse",
            security_returns=security_returns,
            factors=event_factors,
            fitted_model=fit,
            window_start=start,
            window_end=end,
        ).cumulative_abnormal_return
    raise ValueError(
        f"unsupported expected_return_model: {specification.expected_return_model}"
    )


def _validate_run_inputs(
    factors: Sequence[FactorObservation],
    specifications: Sequence[AnalyticalSpecification],
    effect_sizes: Sequence[float],
    idiosyncratic_sds: Sequence[float],
    replicates: int,
) -> None:
    if not factors or not specifications or not effect_sizes or not idiosyncratic_sds:
        raise ValueError("multiverse inputs must not be empty")
    if replicates <= 1:
        raise ValueError("replicates must exceed one")
    if any(value < 0 for value in idiosyncratic_sds):
        raise ValueError("idiosyncratic volatility must be non-negative")
    identifiers = [row.specification_id for row in specifications]
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("specification identifiers must be unique")


def _quantile(values: Sequence[float], probability: float) -> float:
    if not values:
        raise ValueError("quantile values must not be empty")
    if not 0.0 <= probability <= 1.0:
        raise ValueError("quantile probability must lie between zero and one")
    ordered = sorted(float(value) for value in values)
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction
