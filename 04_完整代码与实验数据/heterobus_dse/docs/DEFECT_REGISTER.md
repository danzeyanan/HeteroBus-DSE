# HeteroBus-DSE Defect Register

Tracked remediation ledger against git tag `baseline-tainted`.

## P0: Academic Integrity / Evidence Fabrication
- **F1**: Hardcoded 12-point replay cache for `LLM-Trace-Hybrid` -> Removed `_seed_gemini_proposer_critic_replay`; replaced with live `deepseek-flash` sessions + SHA-256 verified live-only replay.
- **F2**: Synthetic fault injection in `NL2Template` benchmark -> Removed `_build_gemini_nl2template_replay_entries`; replaced with 50 human-authored prompts evaluated live without fault injection or silent fallback.
- **F3**: Fabricated `sim_wall_s = len(recs) * 0.045` -> Replaced with cumulative measured `PersistentSystemCPool` wall time in `RunManifest`.
- **F4**: `BlackBox-LLM` ran 1-Opt with `budget * 310` tokens -> Replaced with live `deepseek-flash` scalar-only proposer (`run_blackbox_llm_dse`), while keeping `BlackBox-1Opt` separately labeled.
- **F5**: Misleading p-value placement in `audit_summary.json` -> Explicit pairwise table with Holm-Bonferroni correction and Vargha-Delaney $A_{12}$ effect sizes.
- **F6**: Asymmetric SimPy oracle & timing scope -> Semantically aligned `simpy_reference_bus.py` (bus released during memory access + memory port contention) + both end-to-end and kernel-only speedup reporting.
- **F7**: Single zero-contention parity test -> Added Hypothesis multi-master contention differential testing against aligned SimPy oracle.
- **F8**: Self-consistency rebuttal checker mixing mismatched SQLite/JSON -> Replaced with `tools/check_claims.py` and `tools/forbid_fabrication.py`.

## P1: Simulation Model Fidelity
- **M1**: Fake `hierarchical_bus` occupying backbone during CDC/pack -> Real two-bus (`Local InterconnectSC` + `BridgeSC` + `Backbone InterconnectSC`) topology with optional `local_slaves` isolation.
- **M2**: Infinite-concurrency `MemoryTargetSC` -> `MemoryControllerSC` with per-bank `busy_until_ps` and shared data port `port_busy_until_ps` contention.
- **M3**: 4-quadrant attribution dropped memory queue/access and resp wait -> 6-state mutually exclusive sweep-line attribution (`compute`, `outstanding_stall`, `arb_wait`, `bus_xfer`, `memory`, `resp_wait`) summing strictly to `active_window_ps`.
- **M4**: Silent deadlock returning `status: "ok"` -> Post-`sc_start()` task completion check returning `status: "deadlock"` with unfinished task IDs.
- **M5**: `decode_slave` silently returned `0` -> Returns `-1` and sets `TLM_ADDRESS_ERROR_RESPONSE` (status `"error"`).
- **M6**: Unbounded ingress FIFO despite backpressure flag -> True bounded `blocked_ingress_` buffer before admission to arbiter queue.
- **M7**: No compute/memory overlap -> Added configurable `MasterSpec.prefetch_depth` (default `0`).
- **M8**: Uncalibrated cost proxy -> Explicitly labeled as uncalibrated assumption in `README.md`, `cost_proxy.py`, and reports.

## P1: Engineering Reliability
- **E1**: Potential `stderr=PIPE` 64KB deadlock -> Background stderr drain thread in `systemc_pool.py`.
- **E2**: No worker timeouts -> Per-call `timeout_s` + `request_id` correlation + POSIX `SIGALRM`/process recovery in `worker_main.cpp` and `systemc_pool.py`.
- **E3**: Silent fallbacks (`except Exception: random`, rule parser fallback, `smoke_ok=True`) -> Explicit failures or `source` tagging; `smoke_sim_ok: bool | None`.
- **E4**: `NL2TemplateCompiler` loop assertion crash -> Fixed validation loop so every candidate is validated cleanly and errors are reported.
- **E5**: Dead `0.5 GB/s` F0 pruning floor -> Workload-deadline-derived F0 check or explicit `min_throughput_floor_gbps` configuration.
- **E6**: `row_policy` vs `page_policy` silently ignored -> `ConfigDict(extra="forbid")` on all Pydantic schemas.
- **E7**: Weakened BoTorch/NSGA-II baselines -> One-hot mixed GP + official `num_restarts`/`raw_samples`/`mc_samples`, NSGA-II `pop_size >= 20` with discrete encoding.
- **E8**: Hardcoded HV bounds `[40, 30, 500]` and `cpu_p99` substitution -> Campaign-union frozen bounds and zero-tx safe `cpu_p99` handling.
- **E9**: Cross-algorithm shared evaluation cache -> Independent empty cache per `(algorithm, seed)`.
- **E10**: Deterministic `step % 4` rule template -> Explicitly labeled `Rule-Trace-Hybrid` vs genuine live `LLM-Trace-Hybrid`.
- **E11**: Unreproducible environment -> `requirements.lock` + verified C++/Python build scripts.
