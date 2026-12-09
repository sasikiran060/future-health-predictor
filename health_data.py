import argparse
import fcntl
import hashlib
import json
import os
import re
import sqlite3
import tempfile
import time
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import urlopen

DATASET = "swc5-untb"
SOURCE = f"https://data.cdc.gov/resource/{DATASET}.json"
CATALOG = f"https://data.cdc.gov/api/views/{DATASET}.json"
RELEASE = 2024
PAGE_SIZE = 1000
KEY_FIELDS = ("locationid", "measureid", "year", "data_value_type")


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def request(params, endpoint=SOURCE):
    url = endpoint + ("?" + urlencode(params) if params else "")
    for attempt in range(4):
        time.sleep(0.25)
        try:
            with urlopen(url, timeout=45) as response:
                return json.load(response)
        except (URLError, TimeoutError) as error:
            if isinstance(error, HTTPError) and error.code not in (429, 500, 502, 503, 504):
                raise
            if attempt == 3:
                raise
            delay = error.headers.get("Retry-After", "") if isinstance(error, HTTPError) else ""
            time.sleep(min(120, int(delay)) if delay.isdecimal() else 2 ** attempt)


def collect(state="IL", fetch=request):
    if not re.fullmatch("[A-Z]{2}", state):
        raise ValueError("State must be a two-letter uppercase code")
    rows = []
    keys = set()
    for offset in range(0, 300000, PAGE_SIZE):
        page = fetch({
            "$where": f"stateabbr = '{state}'",
            "$order": ",".join(KEY_FIELDS),
            "$limit": PAGE_SIZE,
            "$offset": offset,
        })
        if not isinstance(page, list) or len(page) > PAGE_SIZE:
            raise ValueError("Unexpected CDC response")
        for row in page:
            if not isinstance(row, dict) or any(
                not isinstance(row.get(field), str) or not row[field] for field in KEY_FIELDS
            ):
                raise ValueError("Missing or invalid county estimate key")
            key = tuple(row[field] for field in KEY_FIELDS)
            if key in keys or row.get("stateabbr") != state:
                raise ValueError("Duplicate or unexpected state")
            if not re.fullmatch(r"[0-9]{5}", row["locationid"]) or not re.fullmatch(
                r"[0-9]{4}", row["year"]
            ):
                raise ValueError("Invalid county FIPS or survey year")
            for field in ("data_value", "low_confidence_limit", "high_confidence_limit"):
                if row.get(field) is not None and not 0 <= float(row[field]) <= 100:
                    raise ValueError(f"Invalid percentage in {field}")
            lower, upper = (row.get(field) for field in
                            ("low_confidence_limit", "high_confidence_limit"))
            value = row.get("data_value")
            if lower is not None and upper is not None:
                if float(lower) > float(upper):
                    raise ValueError("Reversed confidence interval")
                if value is not None and not float(lower) <= float(value) <= float(upper):
                    raise ValueError("Prevalence falls outside its published confidence interval")
            keys.add(key)
            rows.append(row)
        if len(page) < PAGE_SIZE:
            break
    else:
        raise ValueError("Pagination limit exceeded")
    if not rows:
        raise ValueError("Empty dataset")
    return sorted(rows, key=lambda row: tuple(row[field] for field in KEY_FIELDS))


def atomic_write(path, payload):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as output:
        staging = Path(output.name)
        try:
            output.write(payload)
            output.close()
            staging.replace(path)
        finally:
            staging.unlink(missing_ok=True)


@contextmanager
def storage(root, database_url):
    if database_url:
        import psycopg

        connection = psycopg.connect(database_url)
        bind = "%s"
    else:
        connection = sqlite3.connect(root / "places.sqlite3", timeout=30)
        bind = "?"
    with closing(connection), connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS places_snapshots (
                sha256 TEXT PRIMARY KEY, payload TEXT NOT NULL
            )
        """)
        connection.execute("""
            CREATE TABLE IF NOT EXISTS places_runs (
                dataset TEXT NOT NULL, state TEXT NOT NULL, revision BIGINT NOT NULL,
                metadata TEXT NOT NULL, PRIMARY KEY (dataset, state, revision)
            )
        """)
        yield connection, bind


def revision():
    marker = request({}, CATALOG).get("rowsUpdatedAt")
    if type(marker) is not int or marker <= 0:
        raise ValueError("CDC catalog lacks a usable revision marker")
    return marker


def snapshot(directory="health_snapshots", state="IL", database_url=None,
             fetch=request, get_revision=revision):
    if not re.fullmatch("[A-Z]{2}", state):
        raise ValueError("State must be a two-letter uppercase code")
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    with (root / f".{state}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        failure = root / f"failure-{state}.json"
        try:
            result = _snapshot(root, state, database_url, fetch, get_revision)
        except Exception as error:
            status = {"status": "failed", "checked_utc": utc_now(), "error_type": type(error).__name__}
            atomic_write(failure, json.dumps(status).encode())
            raise
        failure.unlink(missing_ok=True)
        return result


def _snapshot(root, state, database_url, fetch, get_revision):
    checked = utc_now()
    current_revision = get_revision()
    with storage(root, database_url) as (db, bind):
        existing = db.execute(
            f"SELECT metadata FROM places_runs WHERE dataset={bind} AND state={bind} AND revision={bind}",
            (DATASET, state, current_revision),
        ).fetchone()
        if existing:
            metadata = json.loads(existing[0])
        else:
            rows = collect(state, fetch)
            if get_revision() != current_revision:
                raise RuntimeError("Source changed during collection. Retry the ingestion.")
            payload = json.dumps(rows, sort_keys=True, separators=(",", ":"))
            digest = hashlib.sha256(payload.encode()).hexdigest()
            metadata = {
                "dataset": DATASET, "source": SOURCE, "release": RELEASE, "state": state,
                "source_revision": current_revision, "retrieved_utc": utc_now(),
                "sha256": digest, "rows": len(rows),
                "missing_values": sum(row.get("data_value") is None for row in rows),
            }
            db.execute(
                f"INSERT INTO places_snapshots VALUES ({bind}, {bind}) ON CONFLICT DO NOTHING",
                (digest, payload),
            )
            db.execute(
                f"INSERT INTO places_runs VALUES ({bind}, {bind}, {bind}, {bind}) ON CONFLICT DO NOTHING",
                (DATASET, state, current_revision, json.dumps(metadata)),
            )
            stored = db.execute(
                f"SELECT metadata FROM places_runs WHERE dataset={bind} AND state={bind} AND revision={bind}",
                (DATASET, state, current_revision),
            ).fetchone()
            if json.loads(stored[0])["sha256"] != digest:
                raise RuntimeError("Conflicting data for the same source revision")
            metadata = json.loads(stored[0])
        digest = metadata["sha256"]
        payload = db.execute(
            f"SELECT payload FROM places_snapshots WHERE sha256={bind}", (digest,)
        ).fetchone()[0]
        if hashlib.sha256(payload.encode()).hexdigest() != digest:
            raise ValueError("Stored snapshot checksum mismatch")
    atomic_write(root / f"{digest}.json", payload.encode())
    metadata = {**metadata, "checked_utc": checked, "status": "unchanged" if existing else "ingested"}
    atomic_write(root / f"latest-{state}.json", json.dumps(metadata, indent=2).encode())
    return metadata


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", default="health_snapshots")
    parser.add_argument("--state", default="IL")
    args = parser.parse_args()
    if not re.fullmatch("[A-Z]{2}", args.state):
        parser.error("State must be a two-letter uppercase code")
    try:
        print(json.dumps(snapshot(args.directory, args.state, os.getenv("DATABASE_URL"))))
    except Exception as error:
        parser.exit(1, f"Ingestion failed ({type(error).__name__})\n")


if __name__ == "__main__":
    main()
