#!/usr/bin/env bash
# One-command verification of the DFT follow-ups (studies 2 and 4, and the DFT half of study 1).
# Default: verify hashes, re-run analyses from saved records, run tests. --fresh recomputes everything
# (geometries with GFN2-xTB/geomeTRIC, ~190 DFT single points, 12 counterpoise clusters; about 3 h on 6 cores).
set -euo pipefail
cd "$(dirname "$0")"
PY=.venv/bin/python
[ -x "$PY" ] || { python3 -m venv .venv && .venv/bin/pip install -q --only-binary=:all: numpy==2.2.6 scipy==1.15.3 pyscf==2.15.1 pyscf-dispersion==1.7.0 tblite==0.8.0 networkx h5py matplotlib pytest && .venv/bin/pip install -q --no-deps audit/geometric-1.1.1.tar.gz; }
echo "e1bf781611738b00373623768a2504886b3672e0effd813d94ec57ef2c7f1531  inputs/qm_geometries.json" | sha256sum -c -
E="env -i PATH=/usr/bin:/bin HOME=/tmp OMP_NUM_THREADS=${OMP_NUM_THREADS:-6}"
if [ "${1:-}" = "--fresh" ]; then
  mkdir -p results_fresh_backup && mv results/*.json* results_fresh_backup/ 2>/dev/null || true
  $E $PY src/build_analogs.py
fi
$E $PY src/run_analog_dft.py pro hyp4R hyp4S hyp3a hyp3b   # resumable: skips finished records
$E $PY src/run_microsolvation.py
$PY src/analyze_analogs.py
$PY src/analyze_microsolvation.py
$PY -m pytest tests -q
echo "REPRODUCTION OK"
