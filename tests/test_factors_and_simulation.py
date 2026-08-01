import unittest
from datetime import date
from pathlib import Path

from biotech_event_study.estimators import estimate_ff3_event, fit_ff3_model
from biotech_event_study.factors import parse_ff3_daily_csv
from biotech_event_study.simulation import (
    SyntheticSecuritySpec,
    simulate_security_returns,
)

FIXTURE = Path(__file__).parent / "fixtures" / "synthetic_ff3_daily.csv"


class FactorIngestionTests(unittest.TestCase):
    def test_parser_converts_percent_to_decimal(self) -> None:
        factors = parse_ff3_daily_csv(FIXTURE.read_bytes())
        self.assertEqual(len(factors), 6)
        self.assertAlmostEqual(factors[0].market_excess, 0.01)
        self.assertAlmostEqual(factors[0].risk_free, 0.0001)

    def test_parser_rejects_duplicate_or_reversed_dates(self) -> None:
        payload = b",Mkt-RF,SMB,HML,RF\n20250103,1,0,0,0\n20250102,1,0,0,0\n"
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            parse_ff3_daily_csv(payload)


class SemiSyntheticSimulationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.factors = parse_ff3_daily_csv(FIXTURE.read_bytes())
        self.specification = SyntheticSecuritySpec(
            security_id="SYN-001",
            alpha_daily=0.0002,
            beta_market=1.2,
            beta_smb=0.4,
            beta_hml=-0.2,
            idiosyncratic_sd=0.01,
            seed=20260801,
        )

    def test_simulation_is_deterministic(self) -> None:
        first = simulate_security_returns(self.factors, self.specification)
        second = simulate_security_returns(self.factors, self.specification)
        self.assertEqual(first, second)

    def test_injected_effect_is_exactly_recorded(self) -> None:
        event_day = date(2025, 1, 7)
        rows = simulate_security_returns(
            self.factors,
            self.specification,
            injected_effects={event_day: 0.08},
        )
        event = next(row for row in rows if row.trading_date == event_day)
        self.assertAlmostEqual(event.injected_effect, 0.08)
        self.assertAlmostEqual(
            event.security_return - event.expected_return,
            event.idiosyncratic_return + 0.08,
        )

    def test_effect_date_must_exist_in_factor_series(self) -> None:
        with self.assertRaisesRegex(ValueError, "outside"):
            simulate_security_returns(
                self.factors,
                self.specification,
                injected_effects={date(2025, 2, 1): 0.08},
            )

    def test_factor_model_recovers_noise_free_parameters(self) -> None:
        noiseless = SyntheticSecuritySpec(
            security_id="SYN-002",
            alpha_daily=0.0002,
            beta_market=1.2,
            beta_smb=0.4,
            beta_hml=-0.2,
            idiosyncratic_sd=0.0,
            seed=1,
        )
        returns = simulate_security_returns(self.factors, noiseless)
        fit = fit_ff3_model([row.security_return for row in returns], self.factors)
        self.assertAlmostEqual(fit.alpha, noiseless.alpha_daily)
        self.assertAlmostEqual(fit.beta_market, noiseless.beta_market)
        self.assertAlmostEqual(fit.beta_smb, noiseless.beta_smb)
        self.assertAlmostEqual(fit.beta_hml, noiseless.beta_hml)
        self.assertAlmostEqual(fit.residual_sd, 0.0, places=10)

    def test_factor_model_recovers_injected_event_effect(self) -> None:
        noiseless = SyntheticSecuritySpec(
            security_id="SYN-003",
            alpha_daily=0.0002,
            beta_market=1.2,
            beta_smb=0.4,
            beta_hml=-0.2,
            idiosyncratic_sd=0.0,
            seed=1,
        )
        baseline = simulate_security_returns(self.factors, noiseless)
        fit = fit_ff3_model([row.security_return for row in baseline], self.factors)
        event_day = date(2025, 1, 7)
        shocked = simulate_security_returns(
            self.factors, noiseless, injected_effects={event_day: 0.08}
        )
        index = [row.trading_date for row in shocked].index(event_day)
        estimate = estimate_ff3_event(
            event_id="synthetic-event",
            security_returns=[shocked[index].security_return],
            factors=[self.factors[index]],
            fitted_model=fit,
            window_start=0,
            window_end=0,
        )
        self.assertAlmostEqual(estimate.cumulative_abnormal_return, 0.08)

    def test_factor_model_null_event_has_zero_abnormal_return(self) -> None:
        noiseless = SyntheticSecuritySpec(
            security_id="SYN-004",
            alpha_daily=0.0002,
            beta_market=1.2,
            beta_smb=0.4,
            beta_hml=-0.2,
            idiosyncratic_sd=0.0,
            seed=1,
        )
        rows = simulate_security_returns(self.factors, noiseless)
        fit = fit_ff3_model([row.security_return for row in rows], self.factors)
        estimate = estimate_ff3_event(
            event_id="pseudo-event",
            security_returns=[rows[-1].security_return],
            factors=[self.factors[-1]],
            fitted_model=fit,
            window_start=0,
            window_end=0,
        )
        self.assertAlmostEqual(estimate.cumulative_abnormal_return, 0.0)


if __name__ == "__main__":
    unittest.main()
