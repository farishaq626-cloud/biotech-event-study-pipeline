"""Known-truth issuer simulations driven by real market-factor histories."""

from __future__ import annotations

import random
from dataclasses import dataclass
from datetime import date
from typing import Mapping, Sequence

from .factors import FactorObservation


@dataclass(frozen=True)
class SyntheticSecuritySpec:
    """Prespecified data-generating parameters for one simulated security."""

    security_id: str
    alpha_daily: float
    beta_market: float
    beta_smb: float
    beta_hml: float
    idiosyncratic_sd: float
    seed: int

    def __post_init__(self) -> None:
        if not self.security_id.strip():
            raise ValueError("security_id must not be empty")
        if self.idiosyncratic_sd < 0:
            raise ValueError("idiosyncratic_sd must be non-negative")


@dataclass(frozen=True)
class SimulatedReturn:
    trading_date: date
    security_return: float
    expected_return: float
    idiosyncratic_return: float
    injected_effect: float


def simulate_security_returns(
    factors: Sequence[FactorObservation],
    specification: SyntheticSecuritySpec,
    injected_effects: Mapping[date, float] | None = None,
) -> tuple[SimulatedReturn, ...]:
    """Generate deterministic returns without using any observed event outcome."""

    if not factors:
        raise ValueError("factors must not be empty")
    effects = injected_effects or {}
    available_dates = {row.trading_date for row in factors}
    unknown_dates = set(effects).difference(available_dates)
    if unknown_dates:
        raise ValueError(f"injected effects fall outside factor dates: {unknown_dates}")
    generator = random.Random(specification.seed)
    simulated: list[SimulatedReturn] = []
    for factor in factors:
        expected_excess = (
            specification.alpha_daily
            + specification.beta_market * factor.market_excess
            + specification.beta_smb * factor.smb
            + specification.beta_hml * factor.hml
        )
        expected_return = factor.risk_free + expected_excess
        noise = generator.gauss(0.0, specification.idiosyncratic_sd)
        effect = float(effects.get(factor.trading_date, 0.0))
        simulated.append(
            SimulatedReturn(
                trading_date=factor.trading_date,
                security_return=expected_return + noise + effect,
                expected_return=expected_return,
                idiosyncratic_return=noise,
                injected_effect=effect,
            )
        )
    return tuple(simulated)
