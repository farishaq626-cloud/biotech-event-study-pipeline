"""Fama--French daily factor ingestion with explicit units and provenance."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import urllib.request
import zipfile
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path

FF3_DAILY_URL = (
    "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
    "F-F_Research_Data_Factors_daily_CSV.zip"
)


@dataclass(frozen=True)
class FactorObservation:
    """Daily US three-factor observation expressed as decimal simple returns."""

    trading_date: date
    market_excess: float
    smb: float
    hml: float
    risk_free: float


@dataclass(frozen=True)
class FactorSnapshot:
    """Downloaded factor values plus non-secret provenance."""

    observations: tuple[FactorObservation, ...]
    source_url: str
    retrieved_at: datetime
    sha256: str

    def manifest(self) -> dict[str, object]:
        return {
            "schema_version": "1.0.0",
            "source_url": self.source_url,
            "retrieved_at": self.retrieved_at.isoformat(),
            "sha256": self.sha256,
            "row_count": len(self.observations),
            "first_date": self.observations[0].trading_date.isoformat(),
            "last_date": self.observations[-1].trading_date.isoformat(),
            "source_unit": "percent",
            "normalised_unit": "decimal_simple_return",
        }


def parse_ff3_daily_csv(payload: bytes) -> tuple[FactorObservation, ...]:
    """Parse the CSV member distributed inside the official ZIP archive."""

    text = payload.decode("utf-8-sig")
    rows = list(csv.reader(io.StringIO(text)))
    header_index = next(
        (
            index
            for index, row in enumerate(rows)
            if row and row[0].strip() == "" and "Mkt-RF" in row
        ),
        None,
    )
    if header_index is None:
        raise ValueError("Fama-French daily header was not found")
    observations: list[FactorObservation] = []
    for row in rows[header_index + 1 :]:
        if not row or not row[0].strip().isdigit() or len(row[0].strip()) != 8:
            if observations:
                break
            continue
        if len(row) < 5:
            raise ValueError("factor row has fewer than five columns")
        observations.append(
            FactorObservation(
                trading_date=datetime.strptime(row[0].strip(), "%Y%m%d").date(),
                market_excess=float(row[1].strip()) / 100.0,
                smb=float(row[2].strip()) / 100.0,
                hml=float(row[3].strip()) / 100.0,
                risk_free=float(row[4].strip()) / 100.0,
            )
        )
    validate_factor_series(observations)
    return tuple(observations)


def parse_ff3_daily_zip(payload: bytes) -> tuple[FactorObservation, ...]:
    """Extract and parse the single CSV member from an official ZIP payload."""

    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        csv_members = [
            name for name in archive.namelist() if name.lower().endswith(".csv")
        ]
        if len(csv_members) != 1:
            raise ValueError("factor ZIP must contain exactly one CSV member")
        return parse_ff3_daily_csv(archive.read(csv_members[0]))


def download_ff3_daily(timeout_seconds: int = 30) -> tuple[bytes, FactorSnapshot]:
    """Download the official archive and return bytes plus parsed snapshot."""

    request = urllib.request.Request(
        FF3_DAILY_URL,
        headers={"User-Agent": "biotech-event-study/0.1 research software"},
    )
    with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
        payload = response.read()
    snapshot = FactorSnapshot(
        observations=parse_ff3_daily_zip(payload),
        source_url=FF3_DAILY_URL,
        retrieved_at=datetime.now(timezone.utc),
        sha256=hashlib.sha256(payload).hexdigest(),
    )
    return payload, snapshot


def load_normalised_factor_csv(path: str | Path) -> tuple[FactorObservation, ...]:
    """Load the decimal-return representation written by this package."""

    observations: list[FactorObservation] = []
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"trading_date", "market_excess", "smb", "hml", "risk_free"}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(
                f"normalised factor CSV missing columns: {sorted(missing)}"
            )
        for row in reader:
            observations.append(
                FactorObservation(
                    trading_date=date.fromisoformat(row["trading_date"]),
                    market_excess=float(row["market_excess"]),
                    smb=float(row["smb"]),
                    hml=float(row["hml"]),
                    risk_free=float(row["risk_free"]),
                )
            )
    validate_factor_series(observations)
    return tuple(observations)


def write_factor_snapshot(
    archive_payload: bytes,
    snapshot: FactorSnapshot,
    raw_path: str | Path,
    normalised_path: str | Path,
    manifest_path: str | Path,
) -> None:
    """Write private data files and a non-reconstructive provenance manifest."""

    raw = Path(raw_path)
    normalised = Path(normalised_path)
    manifest = Path(manifest_path)
    for path in (raw, normalised, manifest):
        path.parent.mkdir(parents=True, exist_ok=True)
    raw.write_bytes(archive_payload)
    with normalised.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("trading_date", "market_excess", "smb", "hml", "risk_free"))
        for row in snapshot.observations:
            writer.writerow(
                (
                    row.trading_date.isoformat(),
                    row.market_excess,
                    row.smb,
                    row.hml,
                    row.risk_free,
                )
            )
    manifest.write_text(
        json.dumps(snapshot.manifest(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def validate_factor_series(observations: list[FactorObservation]) -> None:
    """Reject empty, duplicated, or unordered official factor records.

    The historical series includes exchange sessions from the former era of
    Saturday trading, so modern weekday rules belong in the study-period
    selector rather than the source parser.
    """

    if not observations:
        raise ValueError("factor series must not be empty")
    previous: date | None = None
    for observation in observations:
        if previous is not None and observation.trading_date <= previous:
            raise ValueError("factor dates must be unique and strictly increasing")
        previous = observation.trading_date
