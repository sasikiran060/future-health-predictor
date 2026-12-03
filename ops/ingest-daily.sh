#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
exec "${HEALTH_PYTHON:-.venv/bin/python}" health_data.py \
    --directory "${HEALTH_SNAPSHOT_DIR:-health_snapshots}" \
    --state "${HEALTH_STATE:-IL}"
