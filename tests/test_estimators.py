import unittest

from biotech_event_study.estimators import (
    cumulative_abnormal_return,
    estimate_market_adjusted_event,
    estimate_market_model_event,
    fit_market_model,
    market_adjusted,
)


class EstimatorTests(unittest.TestCase):
    def test_market_adjustment_recovers_injected_effect(self) -> None:
        market = (0.01, -0.005, 0.002)
        injected = (0.00, 0.08, 0.00)
        security = tuple(m + effect for m, effect in zip(market, injected))
        self.assertEqual(market_adjusted(security, market), injected)

    def test_car_is_arithmetic_sum(self) -> None:
        self.assertAlmostEqual(cumulative_abnormal_return((0.10, -0.05)), 0.05)

    def test_estimator_checks_declared_window_length(self) -> None:
        with self.assertRaisesRegex(ValueError, "window"):
            estimate_market_adjusted_event(
                "evt-001", (0.01,), (0.00,), window_start=-1, window_end=1
            )

    def test_synthetic_null_has_zero_car(self) -> None:
        estimate = estimate_market_adjusted_event(
            "pseudo-001",
            security_returns=(0.01, -0.02, 0.005),
            market_returns=(0.01, -0.02, 0.005),
            window_start=-1,
            window_end=1,
        )
        self.assertAlmostEqual(estimate.cumulative_abnormal_return, 0.0)

    def test_market_model_recovers_parameters_and_event_effect(self) -> None:
        market = tuple((index - 10) * 0.001 for index in range(21))
        security = tuple(0.0003 + 1.4 * value for value in market)
        fitted = fit_market_model(security, market)
        self.assertAlmostEqual(fitted.alpha, 0.0003)
        self.assertAlmostEqual(fitted.beta_market, 1.4)
        self.assertAlmostEqual(fitted.residual_sd, 0.0, places=12)
        event_market = (0.005,)
        event_security = (0.0003 + 1.4 * event_market[0] + 0.06,)
        estimate = estimate_market_model_event(
            event_id="synthetic-market-model",
            security_returns=event_security,
            market_returns=event_market,
            fitted_model=fitted,
            window_start=0,
            window_end=0,
        )
        self.assertAlmostEqual(estimate.cumulative_abnormal_return, 0.06)

    def test_market_model_rejects_constant_benchmark(self) -> None:
        with self.assertRaisesRegex(ValueError, "zero variance"):
            fit_market_model((0.01, 0.02, 0.03), (0.0, 0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
