# HeteroBus-DSE Engineering Rules & Acceptance Gates

## 1. Core Architectural Invariants
- **Single Authoritative Simulation Kernel**: C++17 Accellera SystemC 3.0.1 + TLM-2.0 (`ENABLE_PTHREADS=ON`) is the sole authoritative simulation kernel. Python `simpy_minimal_bus.py` must stay strictly `< 200 LoC` and serve only as the M1 shared-bus parity & speedup baseline.
- **Process Isolation**: Python communicates with SystemC exclusively through the fork-isolated persistent worker `heterobus_sc_worker` (NDJSON-over-Pipe). Never reuse `sc_simcontext` in-process across simulations.
- **Integer Picosecond Timebase**: All internal timestamps, latencies, and clock periods are computed in integer picoseconds (`uint64_t`) derived from `round(1e6 / freq_mhz)` to eliminate floating-point drift and ensure 0-ps analytical parity.
- **Cost Model Honesty**: Uncalibrated hardware costs are strictly labeled `Normalized Hardware Cost Proxy` (dimensionless). Never report uncalibrated costs as absolute silicon area ($\text{mm}^2$).

## 2. Mandatory Verification Gates
1. `ctest --test-dir build --output-on-failure` (compiled with `-DHETEROBUS_ENABLE_ASAN=ON`) must pass with 0 ASan/UBSan errors.
2. `ruff check python/ tests/` must pass with 0 errors.
3. `mypy --strict python/heterobus/` must pass with 0 errors.
4. `pytest tests/ -v` must pass with 100% green, including 0-ps analytical parity and Hypothesis property tests.
5. Never skip failing tests or fabricate results.
