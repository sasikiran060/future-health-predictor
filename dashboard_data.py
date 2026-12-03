import gzip
import hashlib
import io
import json
import os
import re
from pathlib import Path

import pandas as pd
import streamlit as st

from public_data_bundle import CDC_COLUMNS, CDC_METADATA, ROOT

MAX_PAYLOAD_BYTES = 16 * 1024 * 1024


@st.cache_data(max_entries=8, ttl=3600, show_spinner=False)
def _read(path, file_version, digest=None, compressed=False):
    with path.open("rb") as stream:
        payload = stream.read(MAX_PAYLOAD_BYTES + 1)
    if len(payload) > MAX_PAYLOAD_BYTES:
        raise ValueError("Public data artifact exceeds size limit")
    if digest is not None and hashlib.sha256(payload).hexdigest() != digest:
        raise ValueError("Public data artifact checksum mismatch")
    if compressed:
        with gzip.GzipFile(fileobj=io.BytesIO(payload)) as stream:
            payload = stream.read(MAX_PAYLOAD_BYTES + 1)
        if len(payload) > MAX_PAYLOAD_BYTES:
            raise ValueError("Expanded artifact exceeds size limit")
    return json.loads(payload)


def read_artifact(path, digest=None, compressed=False):
    stat = path.stat()
    version = (stat.st_mtime_ns, stat.st_size, stat.st_ino)
    return _read(path, version, digest, compressed)


def read_json(path):
    try:
        payload = read_artifact(path)
        return payload if isinstance(payload, dict) else None
    except (OSError, ValueError, UnicodeError):
        return None


def bundled_manifest():
    metadata = read_json(ROOT / "manifest.json")
    if not metadata or metadata.get("schema") != 1:
        return None
    cdc = metadata.get("cdc")
    if (isinstance(cdc, dict) and set(CDC_METADATA) <= cdc.keys()
            and cdc["state"] == "IL" and isinstance(metadata.get("sha256"), dict)):
        return metadata
    return None


def snapshot_states():
    states = {path.stem[7:] for path in data_root().glob("latest-??.json")}
    manifest = bundled_manifest()
    if manifest:
        states.add(manifest["cdc"]["state"])
    return sorted(states)


def data_root():
    return Path(os.getenv("HEALTH_SNAPSHOT_DIR", "health_snapshots"))


def _cdc_frame(rows):
    frame = pd.DataFrame(rows)
    if frame.empty or not set(CDC_COLUMNS).issubset(frame.columns):
        raise ValueError("CDC snapshot is missing dashboard fields")
    return frame[list(CDC_COLUMNS)]


def load_cdc(state):
    manifest = bundled_manifest()
    root = data_root()
    local_path = root / f"latest-{state}.json"
    try:
        metadata = read_artifact(local_path)
        if not isinstance(metadata, dict) or not set(CDC_METADATA) <= metadata.keys():
            raise ValueError("Incomplete CDC snapshot metadata")
        if metadata["state"] != state:
            raise ValueError("Unexpected CDC snapshot state")
        digest = metadata["sha256"]
        if not re.fullmatch("[a-f0-9]{64}", digest):
            raise ValueError("Invalid CDC snapshot checksum")
        frame = _cdc_frame(read_artifact(root / f"{digest}.json", digest))
        return metadata, frame, "Local pipeline snapshot", False
    except FileNotFoundError:
        local_problem = local_path.exists()
    except (OSError, ValueError, TypeError, KeyError):
        local_problem = True
    if manifest and state == manifest["cdc"]["state"]:
        name = "places-il.json.gz"
        try:
            data = read_artifact(ROOT / name, manifest["sha256"][name], compressed=True)
            frame = _cdc_frame(pd.DataFrame(data["rows"], columns=data["columns"]))
            if len(frame) != manifest["cdc"]["rows"]:
                raise ValueError("CDC bundle row count mismatch")
            return manifest["cdc"], frame, "Bundled release snapshot", local_problem
        except (OSError, ValueError, KeyError, TypeError, EOFError):
            pass
    return None, None, None, local_problem


def load_research(name, required):
    root = Path(os.getenv("HEALTH_RESEARCH_DIR", "research_output"))
    local = read_json(root / name)
    if local and required <= local.keys():
        return local, "Local pipeline artifact"
    manifest = bundled_manifest()
    if manifest:
        try:
            bundled = read_artifact(ROOT / name, manifest["sha256"][name])
            if required <= bundled.keys():
                return bundled, "Bundled release artifact"
        except (OSError, ValueError, KeyError, AttributeError):
            pass
    return None, None
