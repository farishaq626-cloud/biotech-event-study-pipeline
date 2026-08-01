"""Fetch the public factor archive into ignored data directories."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from biotech_event_study.factors import (  # noqa: E402
    download_ff3_daily,
    write_factor_snapshot,
)


def main() -> int:
    archive, snapshot = download_ff3_daily()
    write_factor_snapshot(
        archive,
        snapshot,
        PROJECT_ROOT / "data/raw/F-F_Research_Data_Factors_daily_CSV.zip",
        PROJECT_ROOT / "data/interim/fama_french_3_daily.csv",
        PROJECT_ROOT / "data/provenance/fama_french_3_daily.json",
    )
    print(
        "Fetched "
        f"{len(snapshot.observations)} rows "
        f"({snapshot.observations[0].trading_date} to "
        f"{snapshot.observations[-1].trading_date}); "
        f"SHA-256 {snapshot.sha256}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
