"""Execute and archive the prespecified real-factor multiverse."""

from __future__ import annotations

import csv
import json
import math
import sys
from datetime import date, datetime, timezone
from pathlib import Path
from statistics import fmean

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from biotech_event_study.factors import load_normalised_factor_csv  # noqa: E402
from biotech_event_study.multiverse import (  # noqa: E402
    build_integrity_audit,
    build_specification_manifest,
    run_multiverse,
    specification_manifest_digest,
    summarise_multiverse,
)


def main() -> int:
    factors = tuple(
        row
        for row in load_normalised_factor_csv(
            PROJECT_ROOT / "data/interim/fama_french_3_daily.csv"
        )
        if date(2015, 1, 1) <= row.trading_date <= date(2025, 12, 31)
    )
    specifications = build_specification_manifest()
    effect_sizes = (-0.10, -0.05, -0.02, 0.0, 0.02, 0.05, 0.10)
    volatilities = (0.015, 0.025, 0.040)
    replicates = 100
    estimates = run_multiverse(
        factors=factors,
        specifications=specifications,
        effect_sizes=effect_sizes,
        idiosyncratic_sds=volatilities,
        replicates=replicates,
        seed_root=20260801,
    )
    summaries = summarise_multiverse(estimates)
    diagnostics = _build_dimension_diagnostics(summaries, specifications)
    audit = build_integrity_audit(
        estimates=estimates,
        summaries=summaries,
        specifications=specifications,
        effect_sizes=effect_sizes,
        idiosyncratic_sds=volatilities,
        replicates=replicates,
    )
    provenance = json.loads(
        (PROJECT_ROOT / "data/provenance/fama_french_3_daily.json").read_text(
            encoding="utf-8"
        )
    )
    audit.update(
        {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "factor_snapshot_sha256": provenance["sha256"],
            "factor_rows": len(factors),
            "factor_first_date": factors[0].trading_date.isoformat(),
            "factor_last_date": factors[-1].trading_date.isoformat(),
            "effect_sizes": list(effect_sizes),
            "idiosyncratic_sds": list(volatilities),
            "simulation_seed_root": 20260801,
            "diagnostic_groups": len(diagnostics),
        }
    )
    output_directory = PROJECT_ROOT / "outputs/multiverse"
    output_directory.mkdir(parents=True, exist_ok=True)
    _write_csv(
        output_directory / "specification_manifest.csv",
        [
            {
                **specification.canonical_dict(),
                "event_window": json.dumps(specification.event_window),
                "estimation_window": json.dumps(specification.estimation_window),
            }
            for specification in specifications
        ],
    )
    _write_csv(
        output_directory / "multiverse_summary.csv",
        [summary.as_dict() for summary in summaries],
    )
    _write_csv(
        output_directory / "dimension_diagnostics.csv",
        diagnostics,
    )
    (output_directory / "integrity_audit.json").write_text(
        json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "status": audit["status"],
                "manifest_sha256": specification_manifest_digest(specifications),
                "estimates": len(estimates),
                "summaries": len(summaries),
                "clinical_event_returns_accessed": 0,
            },
            indent=2,
        )
    )
    return 0 if audit["status"] == "PASS" else 1


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError("cannot write an empty CSV")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _build_dimension_diagnostics(
    summaries: tuple[object, ...], specifications: tuple[object, ...]
) -> list[dict[str, object]]:
    specification_lookup = {row.specification_id: row for row in specifications}
    grouped: dict[tuple[str, tuple[int, int], str], list[object]] = {}
    for summary in summaries:
        specification = specification_lookup[summary.specification_id]
        key = (
            specification.timing_rule,
            specification.event_window,
            specification.expected_return_model,
        )
        grouped.setdefault(key, []).append(summary)
    diagnostics: list[dict[str, object]] = []
    for key in sorted(grouped, key=str):
        timing, event_window, model = key
        rows = grouped[key]
        signs = [
            row.sign_recovery_rate for row in rows if row.sign_recovery_rate is not None
        ]
        diagnostics.append(
            {
                "timing_rule": timing,
                "event_window": json.dumps(event_window),
                "expected_return_model": model,
                "scenario_specification_rows": len(rows),
                "mean_absolute_bias": fmean(abs(row.bias) for row in rows),
                "mean_root_mean_squared_error": fmean(
                    row.root_mean_squared_error for row in rows
                ),
                "mean_sign_recovery_rate": fmean(signs) if signs else math.nan,
            }
        )
    return diagnostics


if __name__ == "__main__":
    raise SystemExit(main())
