"""Run the first real-factor, known-truth validation experiment."""

from __future__ import annotations

import json
import sys
from datetime import date, datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from biotech_event_study.factors import load_normalised_factor_csv  # noqa: E402
from biotech_event_study.validation import run_single_day_recovery  # noqa: E402


def main() -> int:
    source = PROJECT_ROOT / "data/interim/fama_french_3_daily.csv"
    provenance_path = PROJECT_ROOT / "data/provenance/fama_french_3_daily.json"
    output_path = PROJECT_ROOT / "outputs/semi_synthetic_smoke_audit.json"
    factors = tuple(
        row
        for row in load_normalised_factor_csv(source)
        if date(2015, 1, 1) <= row.trading_date <= date(2025, 12, 31)
    )
    effect_sizes = (-0.10, -0.05, -0.02, 0.0, 0.02, 0.05, 0.10)
    summaries = run_single_day_recovery(
        factors=factors,
        effect_sizes=effect_sizes,
        replicates=250,
        seed_root=20260801,
    )
    null_summary = next(row for row in summaries if row.injected_effect == 0)
    large_effect_summaries = [
        row for row in summaries if abs(row.injected_effect) >= 0.05
    ]
    checks = {
        "maximum_absolute_bias_at_most_0.005": max(abs(row.bias) for row in summaries)
        <= 0.005,
        "minimum_interval_coverage_at_least_0.85": min(
            row.interval_coverage for row in summaries
        )
        >= 0.85,
        "null_rejection_rate_at_most_0.10": (
            null_summary.null_rejection_rate is not None
            and null_summary.null_rejection_rate <= 0.10
        ),
        "large_effect_sign_recovery_at_least_0.90": all(
            row.sign_recovery_rate is not None and row.sign_recovery_rate >= 0.90
            for row in large_effect_summaries
        ),
    }
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    audit = {
        "schema_version": "1.0.0",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "PASS" if all(checks.values()) else "FAIL",
        "design": "real_factor_semi_synthetic_single_day_smoke_test",
        "factor_snapshot_sha256": provenance["sha256"],
        "factor_rows_in_study_period": len(factors),
        "study_period_first_date": factors[0].trading_date.isoformat(),
        "study_period_last_date": factors[-1].trading_date.isoformat(),
        "replicates_per_effect": 250,
        "simulation_seed_root": 20260801,
        "estimation_window": [-250, -30],
        "event_window": [0, 0],
        "idiosyncratic_sd": 0.025,
        "inference_note": (
            "Normal-approximation smoke diagnostic; not the final confirmatory "
            "inference procedure."
        ),
        "acceptance_checks": checks,
        "results": [summary.as_dict() for summary in summaries],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(audit, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
