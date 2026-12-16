#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"
source .venv/bin/activate

echo "=== Reproducing All 8 Thesis Vector Figures, Dual-Workload DSE & NL2Template Benchmark ==="
make reproduce
echo "=== Reproduction complete: ${ROOT_DIR}/results ==="
