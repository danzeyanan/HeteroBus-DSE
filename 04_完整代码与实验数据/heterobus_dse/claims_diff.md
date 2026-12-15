# HeteroBus-DSE Remediation Claims & Metrics Diff (`quarantine/results_tainted` vs Live Verified `results/`)

> Generated after Phase 0–5 remediation and full live re-execution with `deepseek-flash` (`https://api.deepseek.com`), fixed SystemC 3.0.1 AT kernel, semantically-aligned SimPy oracle, discrete NSGA-II (`pymoo`), and one-hot `SingleTaskGP + qLogNoisyExpectedHypervolumeImprovement` (`BoTorch`).
> **Note:** Original `.docx` thesis and `.pptx` slide files were NOT modified; this document serves as the authoritative provenance diff for updating thesis tables, text, and slides.

---

## 1. Provenance & Verification Methodology Changes

| Item | Old (`quarantine/results_tainted/`) | New (`results/` — Verified Live) |
|---|---|---|
| **LLM Execution Mode** | Synthetic offline `"replay"` (`gemini-2.5-pro-replay` / `gemini-replay-v2`) | **Live API (`deepseek-flash`)**, 510 SHA-256 keyed live replay entries + per-seed `.jsonl` transcripts |
| **Multi-Seed Sample Size** | 5 seeds (`dse_dual_workload_summary.json`) | **10 seeds** (`11, 22, 33, 44, 55, 66, 77, 88, 99, 101`), `budget=40`, 70 run manifests per workload |
| **Evaluator Cache Isolation** | Shared / cross-polluted DSE cache; hardcoded `1.8s` wall-time placeholder | **Strict per-`(algo, seed)` isolated empty cache (`shared_cache=None`)**; real `time.perf_counter()` wall & `sim_wall_s` |
| **HV Normalization Bounds** | Unfrozen / per-curve truncated bounds | **Union-frozen 3D objective bounds** across all pooled feasible evaluations per workload |
| **Statistical Testing** | Unadjusted Mann-Whitney U (`p=0.003968`) + paired WSR | **Holm-Bonferroni adjusted Wilcoxon rank-sum (`p_holm`) + Vargha-Delaney effect size (`A12`)** |
| **SystemC Kernel Physics** | Flat cross-bus proxy, uncontended SRAM/DRAM ports, 4-quadrant overlap double-counting | True 2-bus `BridgeSC` local/backbone isolation, per-bank + shared-port `MemoryTargetSC`, conservative **6-state** sweep-line attribution (`Compute`, `ArbWait`, `BusXfer`, `OutstandingStall`, `Memory`, `RespWait`), deadlock & address-decode error detection |
| **Fabrication & Provenance Gates** | Absent (`verify_rebuttal_evidence_tainted.py` fabricated/hardcoded checks) | `tools/forbid_fabrication.py` (**0 violations**) + `tools/check_claims.py` (**ALL PASSED**) |

---

## 2. Tri-Party Parity, Simulator Speedup & Physical Micro-Benchmarks

### 2.1 Zero-Contention Tri-Party Parity & Simulator Speed (Fig 1, `ResNet-18`)
| Metric | Old (`audit_summary.json`) | New (`results/audit_summary.json`) | Notes |
|---|---|---|---|
| **Tri-Party 0-ps Parity** | PASS (`0 ps` error; `74000 ps`) | **PASS (`0 ps` error; `74000 ps`)** | Re-verified under 6-state attribution + SimPy aligned bus |
| **SystemC AT (QuickThreads)** | `45.28 ms` (`LT=11.55 ms`) | **`81.90 ms` kernel / `115.44 ms` e2e** (`LT=21.34 ms` / `44.36 ms`) | Reflects full `MemoryTargetSC` + 6-state sweep-line + fork IPC |
| **Aligned SimPy Reference** | `315.88 ms` (`6.98x` speedup claim) | **`4292.88 ms` kernel / `4294.86 ms` e2e** | Now models true delta-cycle arbitration + split req/resp + bank/port contention |
| **AT vs Aligned SimPy Speedup** | `6.98x` | **Kernel `52.41x` / E2E `37.20x`** (`TP=9.4509 GB/s` parity vs `LT=6.0323 GB/s`) | Honest split between kernel-only and end-to-end subprocess latency |

### 2.2 Topology & Paired Waveform Micro-Benchmarks (`audit_summary.json` Fig 2, 3, 4, 6 & `screenshots/`)
- **Fig 2 Topology Comparison (CPU P99 / System Throughput)**:
  - `Edge-Vision (ResNet-18)`: `shared_bus=9.4509 GB/s` (`131.0 ns`), `hierarchical_bus=9.4510 GB/s` (`147.0 ns`), `crossbar=9.4509 GB/s` (`131.0 ns`) — memory/DMA-dominated workload shows narrow interconnect sensitivity until port/bank limits saturate.
  - `Edge-LLM (TinyLlama)`: `shared_bus=12.9116 GB/s` (`74.0 ns`), `hierarchical_bus=12.8998 GB/s` (`160.0 ns`), `crossbar=12.9116 GB/s` (`74.0 ns`).
  - `Realtime Mixed-Crit`: `shared_bus=13.4247 GB/s` (`39.75 ns`), `hierarchical_bus=13.4320 GB/s` (`84.75 ns`), `crossbar=13.4612 GB/s` (`20.75 ns`) — Crossbar cuts CPU P99 tail latency by **47.8%** (`39.75 ns -> 20.75 ns`).
- **Paired Causal Waveforms (`results/screenshots/`)**:
  - Pair 1: `SharedBus CPU P99 = 59.75 ns` vs `Crossbar = 20.75 ns`
  - Pair 2: `M=1 TP = 10.36 GB/s` vs `M=8 TP = 13.46 GB/s`
  - Pair 3: VCD signals `['active_master', 'pending_reqs']` exported directly from SystemC `sc_trace`.
- **Fig 3 Heavy Mixed-Criticality Arbiters**:
  - `TDMA`: highest fairness (`Jain = 0.9452`) and lowest CPU P99 (`56.25 ns`) vs `DRR` (`0.7267`, `385.0 ns`), `WRR` (`0.7258`, `386.25 ns`), `RR` (`0.7240`, `383.75 ns`), `FP`/`AXI4_QOS` (`0.6965`, `382.5 ns`).
- **Fig 6 6-State Attribution Snapshot**:
  - Under `RT-OutStall(M=1)`: `rho_outstanding_stall = 0.4130`, `rho_bus_xfer = 0.5277`, `rho_compute = 0.0402`, `rho_memory = 0.0160`, `rho_resp_wait = 0.0020`, `rho_arb_wait = 0.0010` (conservation check passes to `0 ps` in CTest).

---

## 3. Dual-Workload Multi-Seed DSE Comparison (Fig 7 & Fig 8)

### 3.1 Edge-LLM Decode (`edge_llm_decode`, 10 seeds, `budget=40`, `deepseek-flash`)

| Algorithm | Old HV (5 seeds, tainted) | New HV (10 seeds, verified) | New `p_holm` vs `LLM-Trace-Hybrid` | New `A12` | Live LLM Calls/Tokens per Seed |
|---|---:|---:|---:|---:|---|
| **LLM-Trace-Hybrid** | `1.1470 ± 0.0117` | **`1.1165 ± 0.0097`** | *(primary)* | — | `11.0 calls` / `29,047.9 tok` |
| **BoTorch-qNEHVI** | `1.1543 ± 0.0057` *(rank 1 old)* | `1.1046 ± 0.0170` | `0.1212` | `0.71` | `0` |
| **BlackBox-LLM** | `1.1151 ± 0.0157` | `1.1003 ± 0.0084` | **`0.0072`** | `0.88` | `11.0 calls` / `23,900.0 tok` |
| **MOTPE** | `1.0918 ± 0.0615` | `1.0970 ± 0.0313` | `0.1212` | `0.66` | `0` |
| **Rule-Trace-Hybrid** | `1.1355 ± 0.0147` | `1.0828 ± 0.0220` | **`0.0072`** | `0.89` | `0` |
| **Sobol** | `1.0485 ± 0.0292` | `1.0662 ± 0.0092` | **`0.00055`** | `1.00` | `0` |
| **NSGA-II** | `0.9882 ± 0.1479` | `1.0437 ± 0.0281` | **`0.00055`** | `1.00` | `0` |

- **Edge-LLM Key Claim Update**: Under real C++ physics + live `deepseek-flash`, **`LLM-Trace-Hybrid` achieves the highest mean HV (`1.1165 ± 0.0097`)** with statistically significant improvement over `BlackBox-LLM` (`p_holm=0.0072`, `A12=0.88`), `Rule-Trace-Hybrid` (`p_holm=0.0072`, `A12=0.89`), `Sobol` (`p_holm=0.00055`, `A12=1.00`), and `NSGA-II` (`p_holm=0.00055`, `A12=1.00`), and numerically higher mean HV / `A12 > 0.65` vs `BoTorch-qNEHVI` (`1.1046`, `p_holm=0.121`) and `MOTPE` (`1.0970`, `p_holm=0.121`).
- **Edge-LLM TOPSIS Knee Point**:
  - **Old**: `shared_bus / DRR / 512b@600MHz / CIM=2 / split_rw=True` (`TP=26.8129 GB/s`, `Cost=3.3870`, `CPU P99=41.673 ns`, `Jain=0.8179`)
  - **New (`141` Pareto points)**: `shared_bus / DRR / 128b@1000MHz / max_burst=16 / fifo=4 / CIM=2 / split_rw=True` (`TP=13.2527 GB/s`, `Cost=1.7575`, `CPU P99=74.0 ns`, `Jain=0.7979`) — DRAM port/bank contention lowers sustained throughput and shifts the cost-optimal knee from 512-bit to 128-bit@1000 MHz.

### 3.2 Edge-Vision CNN (`edge_vision_resnet18`, 10 seeds, `budget=40`, `deepseek-flash`)

| Algorithm | Old HV (5 seeds, tainted) | New HV (10 seeds, verified) | New `p_holm` vs `LLM-Trace-Hybrid` | New `A12` | Live LLM Calls/Tokens per Seed |
|---|---:|---:|---:|---:|---|
| **BlackBox-LLM** | `0.6873 ± 0.0127` | **`1.1725 ± 0.0382`** | `1.0000` | `0.35` | `11.0 calls` / `23,648.1 tok` |
| **Rule-Trace-Hybrid** | `0.6894 ± 0.0658` | `1.1548 ± 0.0398` | `1.0000` | `0.49` | `0` |
| **BoTorch-qNEHVI** | **`0.8373 ± 0.0262`** | `1.1543 ± 0.0287` | `1.0000` | `0.49` | `0` |
| **MOTPE** | `0.7332 ± 0.0536` | `1.1469 ± 0.0288` | `1.0000` | `0.50` | `0` |
| **LLM-Trace-Hybrid** | `0.8063 ± 0.0309` | `1.1452 ± 0.0572` | *(primary)* | — | `11.0 calls` / `28,938.3 tok` |
| **Sobol** | `0.6503 ± 0.0366` | `1.1126 ± 0.0236` | `0.9617` | `0.62` | `0` |
| **NSGA-II** | `0.5180 ± 0.1030` | `1.0928 ± 0.0481` | `0.3123` | `0.72` | `0` |

- **Edge-Vision Key Claim Update (Honest Negative / Scope Qualification)**:
  - Unlike the tainted baseline claim that `LLM-Trace-Hybrid` always beat `BlackBox-LLM` and `Rule-Trace-Hybrid` across both workloads, on the 47-task CNN pipeline (`ResNet-18`), **scalar-only `BlackBox-LLM` (`1.1725 ± 0.0382`) achieves the highest mean HV**, while `Rule-Trace-Hybrid` (`1.1548`), `BoTorch-qNEHVI` (`1.1543`), `MOTPE` (`1.1469`), and `LLM-Trace-Hybrid` (`1.1452 ± 0.0572`) perform statistically indistinguishably (`p_holm >= 0.31`).
  - **Root insight for thesis**: 6-state bottleneck trace conditioning provides a clear, statistically significant advantage on **compute/tiling-coupled workloads** (`Edge-LLM Decode`, where weight-reload cliffs & DRAM port saturation differentiate architectures), whereas on balanced streaming CNN pipelines (`ResNet-18`), high-variance trace prompts do not beat scalar feedback or GP/TPE surrogates.
- **Edge-Vision TOPSIS Knee Point**:
  - **Old**: `shared_bus / RR / 128b@1500MHz / max_burst=4 / fifo=16 / CIM=2 / split_rw=True` (`TP=15.3538 GB/s`, `Cost=3.0864`, `CPU P99=22.723 ns`, `Jain=0.8892`)
  - **New (`117` Pareto points)**: `shared_bus / AXI4_QOS / 128b@1500MHz / max_burst=16 / fifo=4 / CIM=2 / split_rw=False` (`TP=11.2736 GB/s`, `Cost=2.3776`, `CPU P99=66.711 ns`, `Jain=0.6839`)

---

## 4. NL2Template 3-Layer Guardrail Benchmark

| Metric | Old (`20-case replay`) | New (`50-case live deepseek-flash`) |
|---|---:|---:|
| **Dataset Size** | 20 cases (`6 basic / 6 multi / 8 adversarial`) | **50 stratified cases** (`20 basic / 15 multi / 15 adversarial`) |
| **Pass@1 Rate** | `11 / 20 (55.0%)` | **`39 / 50 (78.0%)`** |
| **Pass@3 Rate (after <=2 LLM self-repairs)** | `20 / 20 (100.0%)` *(inflated in synthetic replay)* | **`42 / 50 (84.0%)`** *(honest pass/fail, zero rule fallback)* |
| **Unresolved Failures** | `0 / 20` | **`8 / 50` (`Failed=8`)** |
| **Category Breakdown (Pass@1 -> Pass@3)** | Basic `6->6`, Multi `5->6`, Adversarial `0->8` | Basic `15/20 -> 15/20 (5 failed)`, Multi `12/15 -> 13/15 (2 failed)`, Adversarial `12/15 -> 14/15 (1 failed)` |
| **Average Repair Rounds** | `0.45` | **`0.40`** |
| **API Calls / Total Tokens** | `29 calls` / `35,050 tokens` | **`70 live calls` / `266,690 tokens`** (`62,816 prompt + 203,874 completion`) |
| **Failure Mode Attribution (`8` unresolved cases)** | N/A | **7/8 failures** (`B03`, `B06`, `B10`, `B14`, `B17`, `M05`, `M13`) failed strict Schema v2 `BridgeConfig` invariant validation on `hierarchical_bus` topologies after 2 repair attempts; **1/8 failure** (`A03_overlapping_slave_addr`) failed address non-overlap + schema checks after 2 repairs. |

---

## 5. Offline 6-Algorithm DSE Reproduction Campaign (`audit_summary.json` / `dse_campaign.sqlite`)
- **Dataset**: 2,400 SystemC AT rows persisted to `results/dse_campaign.sqlite` (`6 algos × 10 seeds × budget 40`, `Edge-LLM Decode 5-layer`).
- **Rule-Trace-Hybrid vs Baselines**: `1.0562` vs `BoTorch-qNEHVI 1.0453` (`p=0.6043`, `A12=0.470`), `Sobol 1.0009` (`p=0.0070`, `A12=0.830`).

---

## 6. Final Verification Gate Status (All Verified Zero-Failure)
- `ctest --test-dir build_release --output-on-failure`: **14/14 PASSED** (`0.10s`)
- `ctest --test-dir build --output-on-failure` (ASan + UBSan + PThreads): **14/14 PASSED** (`1.08s`, 0 sanitizer errors)
- `heterobus doctor`: **PASS** (`Analytical=74000 ps, SystemC_AT=74000 ps, SimPy=74000 ps`)
- `ruff check python/ tests/ tools/ scripts/`: **All checks passed**
- `mypy --strict python/heterobus/`: **Success: no issues found in 36 source files**
- `pytest tests/ -v --tb=short`: **17/17 PASSED** (`7.46s`)
- `python tools/forbid_fabrication.py`: **FABRICATION GATE PASSED** (`0` violations)
- `python tools/check_claims.py`: **ALL CLAIMS & PROVENANCE CHECKS PASSED** (`510` live SHA-256 replay entries, `140` manifests, `2400` SQLite rows, `fig1`–`fig8` PNG/PDF/SVG)
