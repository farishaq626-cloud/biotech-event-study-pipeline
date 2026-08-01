"""Aggregate known-truth recovery experiments for benchmark validation."""

from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass
from statistics import fmean
from typing import Sequence

from .estimators import estimate_ff3_event, fit_ff3_model
from .factors import FactorObservation
from .simulation import SyntheticSecuritySpec, simulate_security_returns


@dataclass(frozen=True)
class RecoverySummary:
    injected_effect: float
    replicates: int
    mean_estimate: float
    bias: float
    root_mean_squared_error: float
    interval_coverage: float
    sign_recovery_rate: float | None
    null_rejection_rate: float | None

    def as_dict(self) -> dict[str, int | float | None]:
        return asdict(self)


def run_single_day_recovery(
    factors: Sequence[FactorObservation],
    effect_sizes: Sequence[float],
    replicates: int,
    seed_root: int,
    estimation_window: tuple[int, int] = (-250, -30),
    idiosyncratic_sd: float = 0.025,
) -> tuple[RecoverySummary, ...]:
    """Run a calibrated single-day recovery experiment on real factors.

    The 95% intervals and null rejection rates are normal-approximation
    diagnostics. Confirmatory inference will later add the prespecified robust
    and resampling methods.
    """

    if replicates <= 0:
        raise ValueError("replicates must be positive")
    if estimation_window[0] >= estimation_window[1] or estimation_window[1] >= 0:
        raise ValueError("estimation_window must be ordered and pre-event")
    minimum_event_index = -estimation_window[0]
    if len(factors) <= minimum_event_index:
        raise ValueError("factor series is too short for the estimation window")
    selector = random.Random(seed_root)
    summaries: list[RecoverySummary] = []
    for effect_index, effect in enumerate(effect_sizes):
        estimates: list[float] = []
        covered: list[bool] = []
        rejected: list[bool] = []
        signs: list[bool] = []
        for replicate in range(replicates):
            event_index = selector.randrange(minimum_event_index, len(factors))
            window_factors = factors[
                event_index + estimation_window[0] : event_index + 1
            ]
            event_day = window_factors[-1].trading_date
            security_seed = seed_root + effect_index * 1_000_000 + replicate
            parameter_generator = random.Random(security_seed + 17)
            specification = SyntheticSecuritySpec(
                security_id=f"SYN-{effect_index:02d}-{replicate:05d}",
                alpha_daily=parameter_generator.uniform(-0.0002, 0.0002),
                beta_market=parameter_generator.uniform(0.7, 1.5),
                beta_smb=parameter_generator.uniform(-0.4, 0.8),
                beta_hml=parameter_generator.uniform(-0.6, 0.6),
                idiosyncratic_sd=idiosyncratic_sd,
                seed=security_seed,
            )
            rows = simulate_security_returns(
                window_factors,
                specification,
                injected_effects={event_day: float(effect)},
            )
            training_end = estimation_window[1] - estimation_window[0] + 1
            training_factors = window_factors[:training_end]
            training_returns = [row.security_return for row in rows[:training_end]]
            fit = fit_ff3_model(training_returns, training_factors)
            estimate = estimate_ff3_event(
                event_id=f"semi-synthetic-{effect_index}-{replicate}",
                security_returns=[rows[-1].security_return],
                factors=[window_factors[-1]],
                fitted_model=fit,
                window_start=0,
                window_end=0,
            ).cumulative_abnormal_return
            estimates.append(estimate)
            half_width = 1.96 * fit.residual_sd
            covered.append(estimate - half_width <= effect <= estimate + half_width)
            rejected.append(abs(estimate) > half_width)
            if effect != 0:
                signs.append(math.copysign(1.0, estimate) == math.copysign(1.0, effect))
        errors = [estimate - effect for estimate in estimates]
        summaries.append(
            RecoverySummary(
                injected_effect=float(effect),
                replicates=replicates,
                mean_estimate=fmean(estimates),
                bias=fmean(errors),
                root_mean_squared_error=math.sqrt(
                    fmean(error * error for error in errors)
                ),
                interval_coverage=fmean(covered),
                sign_recovery_rate=fmean(signs) if signs else None,
                null_rejection_rate=fmean(rejected) if effect == 0 else None,
            )
        )
    return tuple(summaries)
