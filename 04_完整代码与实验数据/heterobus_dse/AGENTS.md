# HeteroBus-DSE Engineering Rules & Acceptance Gates

## 1. Core Architectural & Honesty Invariants
- **Single Source of Truth**: Spec (`Pydantic extra="forbid"`, `schema_version=2`) -> SystemC TLM-2.0 (`BridgeSC` + `MemoryControllerSC` + `InterconnectSC`) -> `RunManifest` -> Figures & Claims (`tools/check_claims.py`).
- **Zero Fabrication / Zero Silent Fallbacks**:
  - Never hardcode synthetic replay decisions, model strings (`gemini|gpt|deepseek`), token counts, or wall-clock multipliers (`tools/forbid_fabrication.py` enforces this via AST).
  - Never silently fall back from an optimizer (`BoTorch`) or `LLMClient` to random/rule stubs without failing or explicitly tagging.
  - Report negative or mixed empirical results honestly.
- **Process Isolation & Timebase**:
  - Python communicates with `heterobus_sc_worker` via `request_id`-correlated NDJSON-over-Pipe with timeouts and background `stderr` draining.
  - All internal timestamps are integer picoseconds (`uint64_t`).
- **Cost Model Honesty**: Uncalibrated hardware costs are strictly labeled `Normalized Hardware Cost Proxy` (uncalibrated dimensionless assumption).

## 2. Mandatory Verification Gates
1. `ctest --test-dir build --output-on-failure` (ASan/UBSan + PThreads) and `ctest --test-dir build_release --output-on-failure` (Release QuickThreads) must pass 100%.
2. `ruff check python/ tests/ tools/ scripts/` must pass with 0 errors.
3. `mypy --strict python/heterobus/` must pass with 0 errors.
4. `pytest tests/ -v` must pass 100% (including differential contention parity, deadlock detection, timeout recovery, hierarchical isolation, DRAM port ceiling, and 6-state conservation).
5. `python tools/forbid_fabrication.py` must pass with exit code 0.
6. `python tools/check_claims.py` must pass after full reproduction.
