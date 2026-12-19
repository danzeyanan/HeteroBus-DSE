# Spec 04: Hybrid AI-Warm-Start DSE & Statistical Significance Protocol

## 1. Multi-Fidelity Pruning (Correct Usage)
- **Fidelity 0 (Analytical Upper Bound)**: Rejects physically infeasible configurations (e.g., peak theoretical bandwidth below hard throughput floor, or zero-contention latency exceeding CPU P99 deadline) before invoking SystemC.
- **Fidelity 1 (SystemC TLM-2.0 AT)**: All surviving candidates are evaluated with full 4-Phase AT contention simulation.
- **Forbidden**: Never use contention-free TLM-LT to prune topologies or arbiters.

## 2. Trace-Guided Hybrid Warm-Start DSE
- **Stage 1 (Trace-Guided Warm-Start, 12 evals)**: Reads compact 6-state bottleneck attribution plus CIM reload ratio and proposes batched (`batch_size=4`) multi-turn architectural moves (e.g., topology upgrade, arbiter switch, bus width/FIFO tuning, CIM capacity expansion).
- **Stage 2 (Numerical Fine Search)**: Injects Stage-1 observations as FrozenTrials into `MOTPE` over the remaining budget.

## 3. Statistical Verification
- Compare `Sobol`, `NSGA-II`, `MOTPE`, `BoTorch-qNEHVI`, `BlackBox-LLM`, `Rule-Trace-Hybrid`, and `LLM-Trace-Hybrid` across **10 random seeds** (`budget=40`) with independent per-seed caches and union-frozen objective bounds.
- Report mean ± std Hypervolume (HV), TOPSIS Knee-Point, one-sided **Mann-Whitney U / Wilcoxon rank-sum test** with **Holm-Bonferroni** adjusted `p_holm`, and **Vargha-Delaney A12** effect size.
