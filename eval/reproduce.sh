#!/usr/bin/env bash
# CareerPilot Retrieval Evaluation Benchmark Reproduction Script
# Regenerates evaluation results from scratch.
# Usage: ./eval/reproduce.sh [--render-only]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

cd "${REPO_ROOT}"
echo "Running CareerPilot retrieval architecture ablation pipeline..."
python eval/run_ablation.py "$@"
echo "Benchmark finished. Results written to eval/results.md and eval/results.json"
