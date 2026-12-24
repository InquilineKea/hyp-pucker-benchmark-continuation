#!/usr/bin/env bash
# One-command offline reproduction & verification script for psi_exo DFT continuation.
# Usage:
#   ./reproduce.sh           # Verify hashes, resume/verify DFT outputs, re-run analysis & tests
#   ./reproduce.sh --fresh   # Recompute control + all 6 missing psi_exo DFT points from scratch
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PYTHON:-${ROOT}/.venv/bin/python}"
if [ ! -x "$PY" ]; then
  PY="$(command -v python3)"
fi
THREADS="${THREADS:-$(nproc 2>/dev/null || echo 4)}"

echo "=== 1. Verifying input SHA-256 checksums ==="
(cd "${ROOT}/inputs" && sha256sum -c SHA256SUMS.txt)

FORCE_FLAG=""
if [ "${1:-}" = "--fresh" ]; then
  echo "=== 2. Fresh recomputation requested (--fresh) ==="
  rm -f "${ROOT}/results/control_reproduction.jsonl" "${ROOT}/results/psi_exo_new_dft.jsonl"
  FORCE_FLAG="--force"
fi

touch "${ROOT}/results/failures.jsonl"

echo "=== 3. Running control & missing psi_exo DFT single points (resumable, offline) ==="
env -i PATH="$(dirname "$PY"):/usr/bin:/bin" HOME="/tmp/pyscf_repro_home" TMPDIR="/tmp" \
  OMP_NUM_THREADS="$THREADS" OPENBLAS_NUM_THREADS="$THREADS" \
  "$PY" "${ROOT}/src/run_psi_exo_dft.py" --root "$ROOT" --mode control --threads "$THREADS" $FORCE_FLAG

env -i PATH="$(dirname "$PY"):/usr/bin:/bin" HOME="/tmp/pyscf_repro_home" TMPDIR="/tmp" \
  OMP_NUM_THREADS="$THREADS" OPENBLAS_NUM_THREADS="$THREADS" \
  "$PY" "${ROOT}/src/run_psi_exo_dft.py" --root "$ROOT" --mode missing --threads "$THREADS" $FORCE_FLAG

echo "=== 3b. Running the 30 remaining planned DFT single points (resumable, offline) ==="
[ "${1:-}" = "--fresh" ] && rm -f "${ROOT}/results/remaining_dft.jsonl"
env -i PATH="$(dirname "$PY"):/usr/bin:/bin" HOME="/tmp/pyscf_repro_home" TMPDIR="/tmp" \
  OMP_NUM_THREADS="$THREADS" OPENBLAS_NUM_THREADS="$THREADS" \
  "$PY" "${ROOT}/src/run_remaining_dft.py" --root "$ROOT" --threads "$THREADS"

echo "=== 4. Running 12-point psi_exo analysis & plotting ==="
env -i PATH="$(dirname "$PY"):/usr/bin:/bin" HOME="/tmp/pyscf_repro_home" TMPDIR="/tmp" \
  "$PY" "${ROOT}/src/analyze_psi_exo.py" "$ROOT"

env -i PATH="$(dirname "$PY"):/usr/bin:/bin" HOME="/tmp/pyscf_repro_home" TMPDIR="/tmp" \
  "$PY" "${ROOT}/src/analyze_all.py" "$ROOT"

echo "=== 5. Running pytest verification suite ==="
env -i PATH="$(dirname "$PY"):/usr/bin:/bin" HOME="/tmp/pyscf_repro_home" TMPDIR="/tmp" \
  "$PY" -m pytest -q "${ROOT}/tests"

echo "=== ALL CHECKS PASSED ==="
