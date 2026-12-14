#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ASAN_PREFIX="${ROOT_DIR}/third_party/install_asan"
REL_PREFIX="${ROOT_DIR}/third_party/install_release"

echo "[bootstrap] Root: ${ROOT_DIR}"
mkdir -p "${ROOT_DIR}/third_party"
cd "${ROOT_DIR}/third_party"

if [ ! -f "systemc-3.0.1/CMakeLists.txt" ]; then
  if [ ! -f systemc-3.0.1.tar.gz ]; then
    curl -fL -A 'Mozilla/5.0 (compatible; Google-Agent; +https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)' \
      -o systemc-3.0.1.tar.gz https://github.com/accellera-official/systemc/archive/refs/tags/3.0.1.tar.gz
  fi
  tar -xzf systemc-3.0.1.tar.gz
fi

if [ ! -f "${ASAN_PREFIX}/lib/libsystemc.so" ]; then
  if [ -f "${ROOT_DIR}/.local/systemc/lib/libsystemc.so" ]; then
    echo "[bootstrap] Reusing existing PThreads SystemC 3.0.1 into ${ASAN_PREFIX}..."
    mkdir -p "${ASAN_PREFIX}"
    cp -a "${ROOT_DIR}/.local/systemc/." "${ASAN_PREFIX}/"
  else
    echo "[bootstrap] Building Accellera SystemC 3.0.1 ASan-compatible (ENABLE_PTHREADS=ON)..."
    cmake -S systemc-3.0.1 -B systemc-build-asan -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CXX_STANDARD=17 \
      -DENABLE_PTHREADS=ON \
      -DBUILD_SHARED_LIBS=ON \
      -DCMAKE_INSTALL_PREFIX="${ASAN_PREFIX}"
    cmake --build systemc-build-asan -j"$(nproc)"
    cmake --install systemc-build-asan
  fi
fi

if [ ! -f "${REL_PREFIX}/lib/libsystemc.so" ]; then
  echo "[bootstrap] Building Accellera SystemC 3.0.1 High-Performance Release (ENABLE_PTHREADS=OFF / QuickThreads)..."
  cmake -S systemc-3.0.1 -B systemc-build-release -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_STANDARD=17 \
    -DENABLE_PTHREADS=OFF \
    -DBUILD_SHARED_LIBS=ON \
    -DCMAKE_INSTALL_PREFIX="${REL_PREFIX}"
  cmake --build systemc-build-release -j"$(nproc)"
  cmake --install systemc-build-release
fi

cd "${ROOT_DIR}"
if [ ! -d ".venv" ]; then
  python3 -m venv --system-site-packages .venv
fi
source .venv/bin/activate
pip install --no-build-isolation --no-deps -q -e .

echo "[bootstrap] Dual SystemC 3.0.1 toolchain (ASan PThreads + Release QuickThreads) ready."
