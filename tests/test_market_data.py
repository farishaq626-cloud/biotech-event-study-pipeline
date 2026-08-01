import unittest
from dataclasses import replace
from datetime import date
from pathlib import Path

from biotech_event_study.market_data import (
    ReturnBasis,
    ReturnStatus,
    assess_event_coverage,
    combine_simple_returns,
    load_standardised_market_csv,
    validate_market_panel,
)

FIXTURE = Path(__file__).parent / "fixtures" / "synthetic_market_daily.csv"


class MarketDataContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.rows = load_standardised_market_csv(FIXTURE)

    def test_synthetic_fixture_loads_with_stable_identifier(self) -> None:
        self.assertEqual(len(self.rows), 6)
        self.assertEqual({row.security_id for row in self.rows}, {"SEC-001"})
        self.assertTrue(all(row.provider == "SYNTHETIC" for row in self.rows))

    def test_duplicate_session_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "duplicate"):
            validate_market_panel([*self.rows, self.rows[-1]])

    def test_out_of_order_sessions_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "strictly ordered"):
            validate_market_panel([self.rows[1], self.rows[0]])

    def test_unadjusted_price_cannot_masquerade_as_total_return(self) -> None:
        with self.assertRaisesRegex(ValueError, "unadjusted_price"):
            replace(self.rows[0], return_basis=ReturnBasis.UNADJUSTED_PRICE)

    def test_missing_status_requires_blank_return(self) -> None:
        with self.assertRaisesRegex(ValueError, "to be blank"):
            replace(self.rows[0], return_status=ReturnStatus.MISSING)

    def test_weekend_session_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "weekend"):
            replace(self.rows[0], trading_date=date(2025, 1, 4))

    def test_delisting_return_is_compounded_not_added(self) -> None:
        self.assertAlmostEqual(combine_simple_returns(0.10, -0.50), -0.45)
        self.assertEqual(combine_simple_returns(None, -1.0), -1.0)

    def test_complete_coverage_uses_trading_offsets(self) -> None:
        report = assess_event_coverage(
            self.rows,
            security_id="SEC-001",
            event_day=date(2025, 1, 7),
            estimation_window=(-3, -1),
            event_window=(0, 1),
        )
        self.assertTrue(report.complete)
        self.assertEqual(report.estimation_rows_observed, 3)
        self.assertEqual(report.event_rows_observed, 2)

    def test_missing_return_fails_coverage(self) -> None:
        rows = list(self.rows)
        rows[2] = replace(
            rows[2], total_return=None, return_status=ReturnStatus.MISSING
        )
        report = assess_event_coverage(
            rows,
            security_id="SEC-001",
            event_day=date(2025, 1, 7),
            estimation_window=(-3, -1),
            event_window=(0, 1),
        )
        self.assertFalse(report.complete)
        self.assertEqual(report.missing_return_dates, (date(2025, 1, 6),))


if __name__ == "__main__":
    unittest.main()
