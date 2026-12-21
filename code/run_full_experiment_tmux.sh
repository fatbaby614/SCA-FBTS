#!/usr/bin/env bash
# =============================================================================
# Full experiment launcher via tmux  (Linux workstation)
#
# Usage:
#   cd /path/to/Sleep-algorithms/code
#   chmod +x run_full_experiment_tmux.sh
#   ./run_full_experiment_tmux.sh
#
# NOTE: This script runs the experiment in the FOREGROUND so the output is
# shown directly in the console. If your SSH session disconnects, the run is
# interrupted. To keep it alive after disconnecting, launch it inside tmux:
#   tmux new -s sleep_run
#   ./run_full_experiment_tmux.sh
#   Ctrl+B then D            (detach; the run keeps going)
#   tmux attach -t sleep_run (reattach to watch progress)
# =============================================================================

set -euo pipefail

# ---- Configuration ----------------------------------------------------------
PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CODE_DIR="${PROJECT_ROOT}/code"
# Results are written directly under results/ (no extra timestamp subdirectory).
# The runner itself already creates date-stamped logs inside this directory.
RESULTS_DIR="${PROJECT_ROOT}/results"
RUN_TAG="run_$(date +%Y%m%d_%H%M%S)"

# Dataset paths (Linux)
SLEEP_EDF_PATH="/mnt/data1/home/tanhuang/datasets/sleep-edf-database-expanded-1.0.0"
ISRUC_PATH="/mnt/data1/home/tanhuang/datasets/ISRUC-SLEEP"
DREAMS_PATH="/mnt/data1/home/tanhuang/datasets/DREAMS/DatabasePatients"

# Environment
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

# ---- Pre-flight checks ------------------------------------------------------
echo "=== Full Experiment Launcher ==="
echo "Project root : ${PROJECT_ROOT}"
echo "Results dir  : ${RESULTS_DIR}"
echo "Sleep-EDF    : ${SLEEP_EDF_PATH}"
echo "ISRUC-Sleep  : ${ISRUC_PATH}"
echo "DREAMS       : ${DREAMS_PATH}"
echo ""

# Verify datasets exist
for d in "${SLEEP_EDF_PATH}" "${ISRUC_PATH}" "${DREAMS_PATH}"; do
    if [ ! -d "$d" ]; then
        echo "[ERROR] Dataset not found: $d"
        exit 1
    fi
done

# Create results directory
mkdir -p "${RESULTS_DIR}"

# Create a per-run log directory (one level under results/, no extra timestamp subdir)
LOG_DIR="${RESULTS_DIR}/logs/${RUN_TAG}"
mkdir -p "${LOG_DIR}"

# ---- Main command -----------------------------------------------------------
CMD=(
    python "${CODE_DIR}/run_all_experiments.py"
    --output-dir "${RESULTS_DIR}"
    --sleep-edf-path "${SLEEP_EDF_PATH}"
    --isruc-path "${ISRUC_PATH}"
    --dreams-path "${DREAMS_PATH}"
    --continue-on-error
)

echo "Command:"
echo "  ${CMD[*]}"
echo ""

# ---- Run in foreground ------------------------------------------------------
echo "============================================================"
echo "  Running experiment in FOREGROUND."
echo "  Full log: ${LOG_DIR}/full_experiment.log"
echo "  Press Ctrl+C to stop the run."
echo "============================================================"
echo ""

cd "${CODE_DIR}"
# Run the full pipeline, streaming output to both the console and the log file.
set +e
${CMD[*]} 2>&1 | tee "${LOG_DIR}/full_experiment.log"
status=${PIPESTATUS[0]}
set -e

echo ""
echo "============================================================"
echo "  Experiment finished with exit code ${status}."
echo "  Full log: ${LOG_DIR}/full_experiment.log"
echo "============================================================"
exit ${status}
