import json
import hashlib
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen
from urllib.parse import urlencode
from urllib.error import URLError

SOURCE = "https://data.cdc.gov/resource/swc5-untb.json"

def request(params):
    for attempt in range(3):
        try:
            with urlopen(SOURCE + "?" + urlencode(params), timeout=60) as response:
                return json.load(response)
        except (URLError, TimeoutError):
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)

def collect(state="IL", fetch=request):
    rows = []
    for offset in range(0, 300000, 1000):
        page = fetch({"$where": "stateabbr = '" + state + "'", "$order": ":id", "$limit": 1000, "$offset": offset})
        if not isinstance(page, list):
            raise ValueError("Unexpected response")
        rows.extend(page)
        if len(page) < 1000:
            break
    else:
        raise ValueError("Pagination limit exceeded")
    if not rows:
        raise ValueError("Empty dataset")
    keys = set()
    for row in rows:
        key = tuple(row[k] for k in ("locationid", "measureid", "year", "data_value_type"))
        if key in keys or row["stateabbr"] != state:
            raise ValueError("Duplicate or unexpected state")
        keys.add(key)
        if row.get("data_value") is not None and not 0 <= float(row["data_value"]) <= 100:
            raise ValueError("Invalid prevalence")
    return rows

def snapshot(directory="health_snapshots", state="IL"):
    rows = collect(state)
    payload = json.dumps(rows, sort_keys=True).encode()
    digest = hashlib.sha256(payload).hexdigest()
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    (root / (digest + ".json")).write_bytes(payload)
    metadata = {"source": SOURCE, "release": 2025, "state": state, "retrieved_utc": datetime.now(timezone.utc).isoformat(), "sha256": digest, "rows": len(rows), "missing_values": sum(r.get("data_value") is None for r in rows)}
    (root / "latest.json").write_text(json.dumps(metadata, indent=2))
    return metadata

if __name__ == "__main__":
    print(snapshot())
