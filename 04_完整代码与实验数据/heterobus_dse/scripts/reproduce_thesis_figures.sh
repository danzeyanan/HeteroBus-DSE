#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"
source .venv/bin/activate

echo "=== Reproducing All 8 Thesis Vector Figures, Perfetto/VCD Traces & Audit Dashboard ==="
heterobus reproduce --out-dir "${ROOT_DIR}/results" --budget 40 --seeds 11 22 33 44 55
echo "=== Reproduction complete: ${ROOT_DIR}/results ==="
