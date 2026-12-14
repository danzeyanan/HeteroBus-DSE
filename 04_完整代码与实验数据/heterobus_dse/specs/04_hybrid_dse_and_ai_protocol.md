# Spec 04: Hybrid AI-Warm-Start DSE & Statistical Significance Protocol

## 1. Multi-Fidelity Pruning (Correct Usage)
- **Fidelity 0 (Analytical Upper Bound)**: Rejects physically infeasible configurations (e.g., peak theoretical bandwidth below hard throughput floor, or zero-contention latency exceeding CPU P99 deadline) before invoking SystemC.
- **Fidelity 1 (Authoritative SystemC TLM-2.0 AT)**: All surviving candidates are evaluated with full 4-Phase AT contention simulation.
- **Forbidden**: Never use contention-free TLM-LT to prune topologies or arbiters.

## 2. Trace-Guided Hybrid Warm-Start DSE
- **Stage 1 (Trace-Guided Proposer-Critic, 10–15 evals)**: Reads structured 4-quadrant bottleneck JSON + CIM reload ratio and proposes targeted architectural moves (e.g., topology upgrade, arbiter switch, bus width/FIFO tuning, CIM capacity expansion).
- **Stage 2 (Numerical Fine Search)**: Injects Stage-1 elite seeds into `NSGA-II` / `MOTPE` / `BoTorch qNEHVI` over the remaining budget.

## 3. Statistical Verification
- Compare `Grid/Sobol`, `NSGA-II`, `MOTPE`, `BoTorch qNEHVI`, `Black-Box LLM`, and `Trace-Guided Hybrid DSE` across **5 random seeds** under both low-budget (`N=40`) and standard-budget (`N=120/200`) regimes.
- Report mean ± std Hypervolume (HV), TOPSIS Knee-Point, and one-sided **Wilcoxon rank-sum / Mann-Whitney U test** (`p < 0.05`).
