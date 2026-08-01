import unittest
from datetime import date, datetime, timezone

from biotech_event_study.calendar import assign_event_day
from biotech_event_study.contracts import EventRecord, ReleaseTiming


class EventRecordTests(unittest.TestCase):
    def make_event(self, **overrides: object) -> EventRecord:
        values = {
            "event_id": "evt-001",
            "nct_id": "NCT12345678",
            "issuer_id": "example-issuer",
            "ticker_at_event": "EXM",
            "source_url": "https://example.org/release",
            "public_timestamp": datetime(2025, 1, 6, 21, 5, tzinfo=timezone.utc),
            "release_timing": ReleaseTiming.AFTER_CLOSE,
            "trial_phase": "PHASE3",
            "primary_endpoint_status": "met",
            "adjudication_status": "dual_agreement",
        }
        values.update(overrides)
        return EventRecord(**values)

    def test_digest_is_stable(self) -> None:
        event = self.make_event()
        self.assertEqual(event.digest(), self.make_event().digest())
        self.assertEqual(len(event.digest()), 64)

    def test_naive_timestamp_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "timezone"):
            self.make_event(public_timestamp=datetime(2025, 1, 6, 21, 5))

    def test_bad_trial_identifier_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "NCT"):
            self.make_event(nct_id="12345678")


class EventDayAssignmentTests(unittest.TestCase):
    def setUp(self) -> None:
        self.sessions = [date(2025, 1, 3), date(2025, 1, 6), date(2025, 1, 7)]

    def test_after_close_moves_to_next_session(self) -> None:
        actual = assign_event_day(
            date(2025, 1, 6), ReleaseTiming.AFTER_CLOSE, self.sessions
        )
        self.assertEqual(actual, date(2025, 1, 7))

    def test_before_open_uses_same_session(self) -> None:
        actual = assign_event_day(
            date(2025, 1, 6), ReleaseTiming.BEFORE_OPEN, self.sessions
        )
        self.assertEqual(actual, date(2025, 1, 6))

    def test_weekend_moves_to_next_session(self) -> None:
        actual = assign_event_day(
            date(2025, 1, 4), ReleaseTiming.NON_TRADING_DAY, self.sessions
        )
        self.assertEqual(actual, date(2025, 1, 6))


if __name__ == "__main__":
    unittest.main()
