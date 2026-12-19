# Spec 03: Analytical Parity, Crossover Phase Diagram & Normalized Cost Proxy

## 1. Little's Law & Gables Roofline
- Minimum outstanding transactions to saturate peak bandwidth:
  `M_out_min = ceil(BW_peak * T_RTT / B_burst)`
- Static Gables/Roofline ridge point: `OI_ridge = Peak_Compute_Ops_s / Peak_Bus_BW_B_s`.

## 2. Six-State Orthogonal Time Attribution
For every initiator, sweep-line interval union partitions active wall-clock time into six mutually exclusive states:
`compute_ps + arb_wait_ps + bus_xfer_ps + outstanding_stall_ps + memory_ps + resp_wait_ps = active_window_ps`
Backward-compatible 4-state projection maps `rho_transfer = rho_bus_xfer + rho_memory` and `rho_contention = rho_arb_wait + rho_resp_wait`.

## 3. Discrete Phase Diagram & Regime Classification
Across discrete bus widths `W in {32, 64, 128, 256, 512}` bits and compute scaling factors, evaluate doubling elasticity `Delta_BW = ln(TP(2W) / TP(W)) / ln(2)`:
- **Outstanding-Latency-Bound**: `rho_outstanding_stall >= 0.35`.
- **Memory-Bound**: `rho_memory >= 0.40` and `Delta_BW < 0.25`.
- **Bandwidth-Bound**: `Delta_BW >= 0.30` or `(rho_bus_xfer + rho_contention) >= 0.50`.
- **Compute-Bound**: otherwise.

## 4. Normalized Hardware Cost Proxy
Without an external foundry calibration YAML, hardware cost is strictly reported as a dimensionless **Normalized Hardware Cost Proxy** combining:
- Topology wiring complexity (`SharedBus < Hierarchical < Crossbar`) scaled by `bus_width_bits` and `num_masters * num_slaves`,
- Ingress FIFO & bridge SRAM bit storage,
- Frequency super-linear penalty `(freq_mhz / 1000.0)^1.4`,
- CIM macro array bit capacity.
