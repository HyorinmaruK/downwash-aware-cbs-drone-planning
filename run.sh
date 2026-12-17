#!/usr/bin/env bash
# Build the environment, run the unit tests, then the studies listed under "entries" in the
# config file (argument 1, default experiment.json; with no "entries", the benchmark cfmp.bench).
# The flight study runs in its own environment (requirements-flight.txt), because
# gym-pybullet-drones needs NumPy >= 2.5.
set -euo pipefail
CONFIG=${1:-experiment.json}           # e.g. bash run.sh experiment-rz.json
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

PY=$(command -v python3.12 || command -v python3)
"$PY" -m venv .venv
.venv/bin/pip install -q -r requirements.txt
.venv/bin/python -m unittest discover -s tests
ENTRIES=$(.venv/bin/python -c "import json; print(' '.join(json.load(open('$CONFIG')).get('entries', ['cfmp.bench'])))")
for entry in $ENTRIES; do
    echo "=== $entry"
    if [ "$entry" = "ext.flight_study" ]; then
        "$PY" -m venv .venv-flight
        # pybullet 3.2.7 builds from source; its bundled zlib needs fdopen kept as a function on recent macOS SDKs
        CFLAGS="-Dfdopen=fdopen" .venv-flight/bin/pip install -q -r requirements-flight.txt
        .venv-flight/bin/python -m "$entry" "$CONFIG"
    else
        .venv/bin/python -m "$entry" "$CONFIG"
    fi
done
