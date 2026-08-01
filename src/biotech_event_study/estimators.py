"""Dependency-free estimators for synthetic feasibility tests."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from .factors import FactorObservation


@dataclass(frozen=True)
class EventEstimate:
    event_id: str
    model: str
    window_start: int
    window_end: int
    abnormal_returns: tuple[float, ...]
    cumulative_abnormal_return: float


@dataclass(frozen=True)
class FactorModelFit:
    """OLS fit of a security's excess return on the US three factors."""

    alpha: float
    beta_market: float
    beta_smb: float
    beta_hml: float
    residual_sd: float
    observations: int


@dataclass(frozen=True)
class MarketModelFit:
    """OLS fit of a security total return on a market total return."""

    alpha: float
    beta_market: float
    residual_sd: float
    observations: int


def market_adjusted(
    security_returns: Sequence[float], market_returns: Sequence[float]
) -> tuple[float, ...]:
    """Subtract benchmark returns after enforcing exact row alignment."""

    if len(security_returns) != len(market_returns):
        raise ValueError("security and market returns must have equal length")
    if not security_returns:
        raise ValueError("return series must not be empty")
    return tuple(
        float(security) - float(market)
        for security, market in zip(security_returns, market_returns, strict=True)
    )


def cumulative_abnormal_return(abnormal_returns: Iterable[float]) -> float:
    """Sum abnormal returns over an event window (the conventional CAR)."""

    values = tuple(float(value) for value in abnormal_returns)
    if not values:
        raise ValueError("abnormal_returns must not be empty")
    return sum(values)


def estimate_market_adjusted_event(
    event_id: str,
    security_returns: Sequence[float],
    market_returns: Sequence[float],
    window_start: int,
    window_end: int,
) -> EventEstimate:
    """Estimate one market-adjusted event window with validation."""

    if window_start > window_end:
        raise ValueError("window_start must not exceed window_end")
    expected_length = window_end - window_start + 1
    if len(security_returns) != expected_length:
        raise ValueError("return count does not match the declared event window")
    abnormal = market_adjusted(security_returns, market_returns)
    return EventEstimate(
        event_id=event_id,
        model="market_adjusted",
        window_start=window_start,
        window_end=window_end,
        abnormal_returns=abnormal,
        cumulative_abnormal_return=cumulative_abnormal_return(abnormal),
    )


def fit_market_model(
    security_returns: Sequence[float], market_returns: Sequence[float]
) -> MarketModelFit:
    """Fit the conventional total-return market model by ordinary least squares."""

    if len(security_returns) != len(market_returns):
        raise ValueError("security and market returns must have equal length")
    if len(security_returns) <= 2:
        raise ValueError("market model requires more observations than parameters")
    market = tuple(float(value) for value in market_returns)
    security = tuple(float(value) for value in security_returns)
    market_mean = sum(market) / len(market)
    security_mean = sum(security) / len(security)
    market_sum_squares = sum((value - market_mean) ** 2 for value in market)
    if market_sum_squares < 1e-20:
        raise ValueError("market return series has zero variance")
    beta = (
        sum(
            (market_value - market_mean) * (security_value - security_mean)
            for market_value, security_value in zip(market, security, strict=True)
        )
        / market_sum_squares
    )
    alpha = security_mean - beta * market_mean
    residuals = [
        security_value - (alpha + beta * market_value)
        for market_value, security_value in zip(market, security, strict=True)
    ]
    residual_sd = math.sqrt(
        sum(residual * residual for residual in residuals) / (len(residuals) - 2)
    )
    return MarketModelFit(
        alpha=alpha,
        beta_market=beta,
        residual_sd=residual_sd,
        observations=len(residuals),
    )


def estimate_market_model_event(
    event_id: str,
    security_returns: Sequence[float],
    market_returns: Sequence[float],
    fitted_model: MarketModelFit,
    window_start: int,
    window_end: int,
) -> EventEstimate:
    """Estimate abnormal returns using a pre-event market-model fit."""

    if window_start > window_end:
        raise ValueError("window_start must not exceed window_end")
    expected_length = window_end - window_start + 1
    if (
        len(security_returns) != expected_length
        or len(market_returns) != expected_length
    ):
        raise ValueError("row count does not match the declared event window")
    abnormal = tuple(
        float(security) - (fitted_model.alpha + fitted_model.beta_market * market)
        for security, market in zip(security_returns, market_returns, strict=True)
    )
    return EventEstimate(
        event_id=event_id,
        model="market_model",
        window_start=window_start,
        window_end=window_end,
        abnormal_returns=abnormal,
        cumulative_abnormal_return=cumulative_abnormal_return(abnormal),
    )


def fit_ff3_model(
    security_returns: Sequence[float],
    factors: Sequence[FactorObservation],
) -> FactorModelFit:
    """Fit a Fama--French three-factor model using ordinary least squares."""

    if len(security_returns) != len(factors):
        raise ValueError("security returns and factors must have equal length")
    parameter_count = 4
    if len(security_returns) <= parameter_count:
        raise ValueError("factor model requires more observations than parameters")
    design = [[1.0, row.market_excess, row.smb, row.hml] for row in factors]
    response = [
        float(security) - row.risk_free
        for security, row in zip(security_returns, factors, strict=True)
    ]
    cross_product = [
        [
            sum(row[column] * row[other] for row in design)
            for other in range(parameter_count)
        ]
        for column in range(parameter_count)
    ]
    cross_response = [
        sum(row[column] * value for row, value in zip(design, response, strict=True))
        for column in range(parameter_count)
    ]
    coefficients = _solve_linear_system(cross_product, cross_response)
    residuals = [
        value - sum(coefficient * item for coefficient, item in zip(coefficients, row))
        for row, value in zip(design, response, strict=True)
    ]
    degrees_of_freedom = len(response) - parameter_count
    residual_sd = math.sqrt(
        sum(residual * residual for residual in residuals) / degrees_of_freedom
    )
    return FactorModelFit(
        alpha=coefficients[0],
        beta_market=coefficients[1],
        beta_smb=coefficients[2],
        beta_hml=coefficients[3],
        residual_sd=residual_sd,
        observations=len(response),
    )


def estimate_ff3_event(
    event_id: str,
    security_returns: Sequence[float],
    factors: Sequence[FactorObservation],
    fitted_model: FactorModelFit,
    window_start: int,
    window_end: int,
) -> EventEstimate:
    """Estimate abnormal returns using a model fit only before the event."""

    if window_start > window_end:
        raise ValueError("window_start must not exceed window_end")
    expected_length = window_end - window_start + 1
    if len(security_returns) != expected_length or len(factors) != expected_length:
        raise ValueError("row count does not match the declared event window")
    abnormal: list[float] = []
    for security_return, factor in zip(security_returns, factors, strict=True):
        expected_excess = (
            fitted_model.alpha
            + fitted_model.beta_market * factor.market_excess
            + fitted_model.beta_smb * factor.smb
            + fitted_model.beta_hml * factor.hml
        )
        expected_total = factor.risk_free + expected_excess
        abnormal.append(float(security_return) - expected_total)
    abnormal_tuple = tuple(abnormal)
    return EventEstimate(
        event_id=event_id,
        model="fama_french_3_factor",
        window_start=window_start,
        window_end=window_end,
        abnormal_returns=abnormal_tuple,
        cumulative_abnormal_return=cumulative_abnormal_return(abnormal_tuple),
    )


def _solve_linear_system(
    matrix: Sequence[Sequence[float]], vector: Sequence[float]
) -> tuple[float, ...]:
    """Solve a small square system by pivoted Gauss--Jordan elimination."""

    size = len(vector)
    if size == 0 or len(matrix) != size or any(len(row) != size for row in matrix):
        raise ValueError("linear system must be non-empty and square")
    augmented = [
        [*(float(value) for value in row), float(target)]
        for row, target in zip(matrix, vector, strict=True)
    ]
    for column in range(size):
        pivot = max(range(column, size), key=lambda row: abs(augmented[row][column]))
        if abs(augmented[pivot][column]) < 1e-14:
            raise ValueError("factor design matrix is singular")
        augmented[column], augmented[pivot] = augmented[pivot], augmented[column]
        pivot_value = augmented[column][column]
        augmented[column] = [value / pivot_value for value in augmented[column]]
        for row in range(size):
            if row == column:
                continue
            multiplier = augmented[row][column]
            augmented[row] = [
                value - multiplier * pivot_item
                for value, pivot_item in zip(
                    augmented[row], augmented[column], strict=True
                )
            ]
    return tuple(row[-1] for row in augmented)
