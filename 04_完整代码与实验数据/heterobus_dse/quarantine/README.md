# Quarantine of Tainted Baseline Artifacts

This directory preserves the pre-remediation artifacts from git tag `baseline-tainted` strictly for forensic diffing and thesis claim auditing (`claims_diff.md`). **None of the files here may be cited or reused as experimental evidence.**

## Why These Artifacts Were Quarantined (F1–F8)

- **F1 (`llm_replay_cache_tainted.json`)**: `LLM-Trace-Hybrid` used 12 hand-authored design points written into `configs/llm_replay_cache.json` by `_seed_gemini_proposer_critic_replay` with fabricated `"model": "gemini-2.5-pro-replay"`, `prompt_tokens = 520 + step*35`, and `recorded_latency_ms = 680.0`.
- **F2 (`results_tainted/nl2template_benchmark_report.json`)**: `NL2Template` Pass@1 (55%) -> Pass@3 (100%) was constructed by injecting deliberate faults into 9/20 cases and returning `_deterministic_nl_parse` output as "self-repair".
- **F3 (`results_tainted/dse_dual_workload_summary.json`)**: `mean_sim_wall_s` was hardcoded as `len(recs) * 0.045` (= `1.8` s for 40 evals) rather than measured wall-clock time.
- **F4**: `BlackBox-LLM` actually executed random 1-Opt hill climbing while adding `budget * 310` synthetic tokens.
- **F5**: `audit_summary.json` juxtaposed a `p=0.003968` value (against Sobol/BlackBox) next to BoTorch-qNEHVI.
- **F6**: Speedup compared blocking single-resource SimPy (holding bus during memory access) against SystemC `sc_start()`-only internal time.
- **F7**: Zero-ps tri-party parity was checked only on a contention-free 2-task serial SRAM template.
- **F8**: `verify_rebuttal_evidence.py` mixed SQLite rows from `cli reproduce` with `dse_dual_workload_summary.json` assuming fixed `split_rw=True, fifo=8`.
