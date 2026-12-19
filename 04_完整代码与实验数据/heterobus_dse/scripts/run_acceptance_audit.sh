#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"
if [ ! -f ".venv/bin/activate" ]; then
  echo "[error] Missing .venv; run scripts/bootstrap_toolchain.sh first." >&2
  exit 1
fi
source .venv/bin/activate

echo "=== [1/5] Building C++17 SystemC 3.0.1 (ASan/UBSan + PThreads) & Running GTest ==="
rm -f build/CMakeCache.txt
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo -DHETEROBUS_ENABLE_ASAN=ON
cmake --build build -j"$(nproc)"
SYSTEMC_DISABLE_COPYRIGHT_MESSAGE=1 ctest --test-dir build --output-on-failure

echo "=== [2/5] Building High-Performance Release Worker (QuickThreads, -O3) & Running GTest ==="
rm -f build_release/CMakeCache.txt
cmake -B build_release -G Ninja -DCMAKE_BUILD_TYPE=Release -DHETEROBUS_ENABLE_ASAN=OFF
cmake --build build_release --target heterobus_sc_worker heterobus_sc_cli heterobus_tests -j"$(nproc)"
SYSTEMC_DISABLE_COPYRIGHT_MESSAGE=1 ctest --test-dir build_release --output-on-failure

echo "=== [3/5] Running Ruff Lint Gate ==="
ruff check python/ tests/ tools/ scripts/

echo "=== [4/5] Running Mypy Strict Type-Check Gate ==="
mypy --strict python/heterobus/

echo "=== [5/5] Running Pytest + Fabrication/Claims Audit + heterobus doctor ==="
pytest tests/ -v --tb=short
python tools/forbid_fabrication.py
python tools/check_claims.py
python -O tools/check_claims.py
heterobus doctor

echo "=== ALL ACCEPTANCE AUDIT GATES PASSED (EXIT 0) ==="
