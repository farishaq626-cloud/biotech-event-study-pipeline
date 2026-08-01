"""Data contracts that keep event construction auditable and leakage-aware."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any

_NCT_PATTERN = re.compile(r"^NCT\d{8}$")


class ReleaseTiming(str, Enum):
    """Relationship between disclosure time and the exchange session."""

    BEFORE_OPEN = "before_open"
    DURING_SESSION = "during_session"
    AFTER_CLOSE = "after_close"
    NON_TRADING_DAY = "non_trading_day"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class EventRecord:
    """Minimum auditable record for one candidate clinical disclosure.

    ``public_timestamp`` is the earliest defensible time at which the source
    was public. It must never be inferred from the later share-price response.
    """

    event_id: str
    nct_id: str
    issuer_id: str
    ticker_at_event: str
    source_url: str
    public_timestamp: datetime
    release_timing: ReleaseTiming
    trial_phase: str
    primary_endpoint_status: str
    adjudication_status: str
    confounder_flags: tuple[str, ...] = field(default_factory=tuple)
    notes: str = ""

    def __post_init__(self) -> None:
        if not self.event_id.strip():
            raise ValueError("event_id must not be empty")
        if not _NCT_PATTERN.fullmatch(self.nct_id):
            raise ValueError("nct_id must match NCT followed by eight digits")
        if self.public_timestamp.tzinfo is None:
            raise ValueError("public_timestamp must include a timezone")
        if self.public_timestamp.utcoffset() is None:
            raise ValueError("public_timestamp must have a valid UTC offset")
        if not self.source_url.startswith(("https://", "http://")):
            raise ValueError("source_url must be an HTTP(S) URL")
        if self.trial_phase not in {"PHASE2", "PHASE3"}:
            raise ValueError("MVP trial_phase must be PHASE2 or PHASE3")
        if self.primary_endpoint_status not in {"met", "not_met", "mixed", "unclear"}:
            raise ValueError("unsupported primary_endpoint_status")
        if self.adjudication_status not in {
            "single_review",
            "dual_agreement",
            "resolved_disagreement",
            "unresolved",
        }:
            raise ValueError("unsupported adjudication_status")

    def canonical_dict(self) -> dict[str, Any]:
        """Return a stable JSON-compatible representation for provenance."""

        payload = asdict(self)
        payload["public_timestamp"] = self.public_timestamp.isoformat()
        payload["release_timing"] = self.release_timing.value
        payload["confounder_flags"] = list(self.confounder_flags)
        return payload

    def digest(self) -> str:
        """SHA-256 digest of the canonical event record."""

        encoded = json.dumps(
            self.canonical_dict(), sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()
