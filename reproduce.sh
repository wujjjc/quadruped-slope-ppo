#!/usr/bin/env bash
# Run from any directory with the project environment activated.
set -euo pipefail
cd "$(dirname "$0")"
PYTHON="${PYTHON:-python3}"
PLOT_PYTHON="${PLOT_PYTHON:-$PYTHON}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
case "${1:-}" in
  '') "$PYTHON" run_jobs.py ;;
  --eval-only) echo "Using the existing actor weights and training logs." ;;
  --verify) exec "$PYTHON" verify.py ;;
  *) echo 'Usage: bash reproduce.sh [--eval-only|--verify]' >&2; exit 2 ;;
esac
"$PYTHON" evaluate.py
"$PYTHON" statistics_report.py
"$PYTHON" export.py
"$PYTHON" verify.py
"$PYTHON" checks.py
"$PYTHON" torque_replay.py
"$PLOT_PYTHON" make_figures.py
echo "Done. See results/summary.csv, results/contrasts.csv, and figures/."
