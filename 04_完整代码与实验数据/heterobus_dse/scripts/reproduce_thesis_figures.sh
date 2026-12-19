#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"
if [ ! -f ".venv/bin/activate" ]; then
  echo "[error] Missing .venv; run scripts/bootstrap_toolchain.sh first." >&2
  exit 1
fi
source .venv/bin/activate

echo "=== Reproducing All 8 Thesis Vector Figures, Dual-Workload DSE & NL2Template Benchmark ==="
make reproduce
echo "=== Reproduction complete: ${ROOT_DIR}/results ==="
