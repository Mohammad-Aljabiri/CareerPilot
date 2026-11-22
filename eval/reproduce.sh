#!/usr/bin/env bash
# CareerPilot Retrieval Evaluation Benchmark Reproduction Script
# Usage: ./eval/reproduce.sh [--check-determinism] [--render-only]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

cd "${REPO_ROOT}"

# Detect Python interpreter from knowledge-base virtual environment
if [[ -f "${REPO_ROOT}/knowledge-base/.venv/Scripts/python.exe" ]]; then
    PYTHON_EXE="${REPO_ROOT}/knowledge-base/.venv/Scripts/python.exe"
elif [[ -f "${REPO_ROOT}/knowledge-base/.venv/bin/python" ]]; then
    PYTHON_EXE="${REPO_ROOT}/knowledge-base/.venv/bin/python"
elif command -v python &>/dev/null; then
    PYTHON_EXE="python"
else
    echo "ERROR: Could not locate Python interpreter in knowledge-base/.venv/Scripts/python.exe or system PATH."
    exit 1
fi

echo "Using Python interpreter: ${PYTHON_EXE}"

CHECK_DETERMINISM=false
PASSTHROUGH_ARGS=()

for arg in "$@"; do
    if [[ "${arg}" == "--check-determinism" ]]; then
        CHECK_DETERMINISM=true
    else
        PASSTHROUGH_ARGS+=("${arg}")
    fi
done

if [[ "${CHECK_DETERMINISM}" == "true" ]]; then
    echo "=========================================================================="
    echo "Executing Full Evaluation Pipeline Twice with Fixed Seed (seed=42)..."
    echo "=========================================================================="
    
    echo "--- RUN 1 ---"
    "${PYTHON_EXE}" eval/run_ablation.py "${PASSTHROUGH_ARGS[@]}"
    cp eval/results.json eval/cache/results_run1.json
    
    echo "--- RUN 2 ---"
    "${PYTHON_EXE}" eval/run_ablation.py "${PASSTHROUGH_ARGS[@]}"
    cp eval/results.json eval/cache/results_run2.json

    echo "--- Programmatic Determinism Verification ---"
    "${PYTHON_EXE}" eval/check_determinism.py eval/cache/results_run1.json eval/cache/results_run2.json
    echo "Determinism check PASSED. Both runs produced identical metric results."
else
    echo "Running CareerPilot retrieval architecture ablation pipeline..."
    "${PYTHON_EXE}" eval/run_ablation.py "${PASSTHROUGH_ARGS[@]}"
fi

echo "Benchmark finished. Results written to eval/results.md, eval/results.json, and knowledge-base/data/eval_results.json"
