import unittest
from datetime import date, timedelta

from biotech_event_study.factors import FactorObservation
from biotech_event_study.multiverse import (
    build_integrity_audit,
    build_specification_manifest,
    run_multiverse,
    specification_manifest_digest,
    summarise_multiverse,
)


def make_factors(count: int = 320) -> tuple[FactorObservation, ...]:
    rows: list[FactorObservation] = []
    current = date(2023, 1, 2)
    index = 0
    while len(rows) < count:
        if current.weekday() < 5:
            rows.append(
                FactorObservation(
                    trading_date=current,
                    market_excess=((index % 11) - 5) * 0.001,
                    smb=((index * index % 13) - 6) * 0.0005,
                    hml=(((index * 7) % 17) - 8) * 0.0004,
                    risk_free=0.0001,
                )
            )
            index += 1
        current += timedelta(days=1)
    return tuple(rows)


class MultiverseTests(unittest.TestCase):
    def setUp(self) -> None:
        self.specifications = build_specification_manifest()

    def test_manifest_has_24_unique_hashed_specifications(self) -> None:
        self.assertEqual(len(self.specifications), 24)
        self.assertEqual(len({row.specification_id for row in self.specifications}), 24)
        self.assertEqual(len(specification_manifest_digest(self.specifications)), 64)

    def test_noise_free_timing_control_captures_and_misses_effect(self) -> None:
        estimates = run_multiverse(
            factors=make_factors(),
            specifications=self.specifications,
            effect_sizes=(0.0, 0.08),
            idiosyncratic_sds=(0.0,),
            replicates=2,
            seed_root=11,
        )
        correct_id = next(
            row.specification_id
            for row in self.specifications
            if row.event_window == (0, 0)
            and row.estimation_window == (-250, -30)
            and row.expected_return_model == "fama_french_3_factor"
            and row.timing_rule == "exchange_session_aware"
        )
        naive_id = next(
            row.specification_id
            for row in self.specifications
            if row.event_window == (0, 0)
            and row.estimation_window == (-250, -30)
            and row.expected_return_model == "fama_french_3_factor"
            and row.timing_rule == "naive_same_calendar_session"
        )
        correct = [
            row.estimated_car
            for row in estimates
            if row.specification_id == correct_id and row.injected_effect == 0.08
        ]
        naive = [
            row.estimated_car
            for row in estimates
            if row.specification_id == naive_id and row.injected_effect == 0.08
        ]
        self.assertTrue(all(abs(value - 0.08) < 1e-10 for value in correct))
        self.assertTrue(all(abs(value) < 1e-10 for value in naive))

    def test_integrity_audit_matches_cartesian_design(self) -> None:
        effects = (0.0, 0.05)
        volatilities = (0.01,)
        estimates = run_multiverse(
            factors=make_factors(),
            specifications=self.specifications,
            effect_sizes=effects,
            idiosyncratic_sds=volatilities,
            replicates=2,
            seed_root=22,
        )
        summaries = summarise_multiverse(estimates)
        self.assertTrue(
            all(
                row.estimate_q025 <= row.estimate_median <= row.estimate_q975
                for row in summaries
            )
        )
        audit = build_integrity_audit(
            estimates,
            summaries,
            self.specifications,
            effects,
            volatilities,
            replicates=2,
        )
        self.assertEqual(audit["status"], "PASS")
        self.assertEqual(audit["estimates_observed"], 96)
        self.assertEqual(audit["summaries_observed"], 48)
        self.assertEqual(audit["duplicate_estimate_keys"], 0)


if __name__ == "__main__":
    unittest.main()
