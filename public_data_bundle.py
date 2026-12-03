"""Build deployment assets from verified public-data pipeline outputs."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "public_data"
CDC_COLUMNS = (
    "locationname", "locationid", "measure", "measureid", "data_value_type", "year",
    "data_value", "low_confidence_limit", "high_confidence_limit",
)
CDC_METADATA = (
    "dataset", "source", "release", "state", "source_revision", "retrieved_utc",
    "sha256", "rows", "missing_values",
)
NHANES_KEYS = (
    "source", "cycle", "rows", "sha256", "retrieved_utc", "input_mode",
    "unweighted_sample_age_counts",
)
EVALUATION_KEYS = (
    "version", "source", "sha256", "evaluated_utc", "scikit_learn", "seed", "threshold",
    "split_sizes", "selected", "validation", "test", "source_rows", "unique_predictor_rows",
    "test_discrimination_ci_95", "calibration", "importance", "subgroups", "input_mode",
    "model_sha256",
)


def json_bytes(data):
    return json.dumps(data, separators=(",", ":"), sort_keys=True).encode()


def build(cdc_root, research_root, output):
    metadata = json.loads((cdc_root / "latest-IL.json").read_bytes())
    if metadata["state"] != "IL" or metadata["dataset"] != "swc5-untb":
        raise ValueError("Unexpected CDC release or state")
    source_digest = metadata["sha256"]
    if len(source_digest) != 64 or any(c not in "abcdef0123456789" for c in source_digest):
        raise ValueError("Invalid CDC checksum")
    payload = (cdc_root / f"{source_digest}.json").read_bytes()
    if hashlib.sha256(payload).hexdigest() != source_digest:
        raise ValueError("CDC source checksum mismatch")
    rows = json.loads(payload)
    if len(rows) != metadata["rows"] or any(row["stateabbr"] != "IL" for row in rows):
        raise ValueError("Unexpected CDC source rows")
    evaluation = json.loads((research_root / "evaluation.json").read_bytes())
    nhanes = json.loads((research_root / "nhanes.json").read_bytes())
    if evaluation.get("input_mode") != "official download" or nhanes.get("input_mode") != "official download":
        raise ValueError("Generate research artifacts directly from the official sources")
    data = {
        "places-il.json.gz": gzip.compress(json_bytes({
            "columns": CDC_COLUMNS,
            "rows": [[row.get(key) for key in CDC_COLUMNS] for row in rows],
        }), mtime=0),
        "nhanes.json": json_bytes({key: nhanes[key] for key in NHANES_KEYS}),
        "evaluation.json": json_bytes({key: evaluation[key] for key in EVALUATION_KEYS}),
    }
    manifest = {
        "schema": 1,
        "cdc": {key: metadata[key] for key in CDC_METADATA},
        "sha256": {name: hashlib.sha256(blob).hexdigest() for name, blob in data.items()},
    }
    output.mkdir(parents=True, exist_ok=True)
    for name, blob in data.items():
        (output / name).write_bytes(blob)
    (output / "manifest.json").write_bytes(json_bytes(manifest) + b"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cdc", type=Path, default=Path("health_snapshots"))
    parser.add_argument("--research", type=Path, default=Path("research_output"))
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    build(args.cdc, args.research, args.output)
