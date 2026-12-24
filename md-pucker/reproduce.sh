#!/usr/bin/env bash
# One-command verification of the explicit-water GPU pucker-MD continuation.
# Verifies input hashes, platform agreement, analysis and tests. Does NOT rerun MD by default
# (200 ns of production MD); pass --smoke to run a 1 ns CUDA smoke test, --rerun for full reproduction.
set -euo pipefail
cd "$(dirname "$0")"
PY=.venv/bin/python
[ -x "$PY" ] || { python3 -m venv .venv && .venv/bin/pip install -q --only-binary=:all: "openmm[cuda12]==8.6.1" numpy matplotlib pytest; }
while read -r h p; do echo "$h  $p" | sha256sum -c - >/dev/null || { echo "HASH MISMATCH: $p"; exit 1; }; done < inputs_SHA256SUMS.txt
echo "inputs: SHA-256 OK"
case "${1:-}" in
  --smoke) $PY src/run_md.py dipeptide 1 ff19SB --out /tmp/md_smoke ;;
  --rerun) echo "full reproduction = 200 ns x 2 starts x 5 FFs; resuming any partial runs"; 
           $PY src/run_md.py dipeptide 20 ff99SB ff14SB ff19SB C36m C36mGP --seed 1
           $PY src/run_md.py dipeptide_endo 20 ff99SB ff14SB ff19SB C36m C36mGP --seed 2 ;;
esac
$PY src/check_platforms.py
$PY src/analyze_md.py
$PY -m pytest tests/ -q
echo "REPRODUCTION OK"
