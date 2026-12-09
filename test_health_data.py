import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

from health_data import collect, request, snapshot


def example():
    return dict(locationid="17167", measureid="DIABETES", year="2023",
                data_value_type="Crude prevalence", stateabbr="IL", data_value="10")


class IngestionTests(unittest.TestCase):
    def test_pagination(self):
        row = example()
        with patch("health_data.PAGE_SIZE", 1):
            self.assertEqual(collect(fetch=lambda q: [] if q["$offset"] else [row]), [row])

    def test_invalid(self):
        row = example()
        for bad in ([row, row], [], {"error": True}, [{**row, "data_value": "NaN"}],
                    [{**row, "stateabbr": "AL"}], [{}]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                collect(fetch=lambda params: bad)
        with self.assertRaises(ValueError):
            collect("I'")

    def test_confidence_interval_preserves_bounds(self):
        row = {**example(), "low_confidence_limit": "8.1", "high_confidence_limit": "11.2"}
        self.assertEqual(collect(fetch=lambda params: [row]), [row])
        with self.assertRaisesRegex(ValueError, "outside"):
            collect(fetch=lambda params: [{**row, "data_value": "12"}])
        with self.assertRaisesRegex(ValueError, "Reversed"):
            collect(fetch=lambda params: [{**row, "low_confidence_limit": "12"}])

    def test_retry_transient_http(self):
        error = HTTPError("https://example.invalid", 429, "Limit", {"Retry-After": "1"}, None)
        with patch("health_data.urlopen", side_effect=error) as opener, patch("health_data.time.sleep") as sleep:
            with self.assertRaises(HTTPError):
                request({})
            self.assertEqual(opener.call_count, 4)
            sleep.assert_any_call(1)

    def check_idempotency(self, database_url=None):
        with tempfile.TemporaryDirectory() as tmp, patch("health_data.DATASET", os.urandom(8).hex()):
            first = snapshot(tmp, database_url=database_url, fetch=lambda q: [example()],
                             get_revision=lambda: 1)
            with patch("health_data.collect", side_effect=AssertionError("Fetched unchanged rows")):
                second = snapshot(tmp, database_url=database_url, get_revision=lambda: 1)
            after_revision = snapshot(tmp, database_url=database_url, fetch=lambda q: [example()],
                                      get_revision=lambda: 2)
            self.assertEqual(first["retrieved_utc"], second["retrieved_utc"])
            self.assertEqual(first["sha256"], after_revision["sha256"])
            self.assertEqual(second["status"], "unchanged")
            self.assertEqual(len(list(Path(tmp).glob("*.json"))), 2)
            self.assertEqual(json.loads((Path(tmp) / "latest-IL.json").read_bytes()), after_revision)

    def test_sqlite_idempotency(self):
        self.check_idempotency()

    @unittest.skipUnless(os.getenv("TEST_DATABASE_URL"), "PostgreSQL integration endpoint unavailable")
    def test_postgres_idempotency(self):
        self.check_idempotency(os.environ["TEST_DATABASE_URL"])

    def test_revision_change_leaves_previous_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            snapshot(tmp, fetch=lambda q: [example()], get_revision=lambda: 1)
            path = Path(tmp) / "latest-IL.json"
            previous = path.read_bytes()
            markers = iter([2, 3])
            with self.assertRaises(RuntimeError):
                snapshot(tmp, fetch=lambda q: [example()], get_revision=lambda: next(markers))
            self.assertEqual(path.read_bytes(), previous)
            status = Path(tmp) / "failure-IL.json"
            self.assertEqual(json.loads(status.read_bytes())["error_type"], "RuntimeError")
            snapshot(tmp, get_revision=lambda: 1)
            self.assertFalse(status.exists())
