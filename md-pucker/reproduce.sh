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
           $PY src/run_md.py dipeptide_endo 20 ff99SB ff14SB ff19SB C36m C36mGP --seed 2
           F="ff99SB ff14SB ff19SB C36m C36mGP"
           $PY src/run_umbrella.py 2 $F
           $PY src/run_umbrella.py 2 $F --system pro_dipeptide --out md_umbrella_pro --seed 12
           $PY src/run_md.py pro_dipeptide 10 $F --seed 3; $PY src/run_md.py pro_dipeptide_endo 10 $F --seed 4
           $PY src/run_helix.py 20 $F --seed 21; $PY src/run_helix.py 10 $F --pull 0.05 --seed 31 ;;
esac
$PY src/check_platforms.py
$PY src/analyze_md.py
# follow-up studies 3, 1, 5, 7 (see FOLLOWUPS.md); analyses only, from saved windows/chunks
$PY src/analyze_umbrella.py > /dev/null
$PY src/analyze_pro_vs_hyp.py --redo
if [ -d md_helix ]; then $PY src/analyze_helix.py > /dev/null; fi
$PY -m pytest tests/ -q
echo "REPRODUCTION OK"
