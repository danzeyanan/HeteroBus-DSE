# Spec 03: Analytical Parity, Crossover Phase Diagram & Normalized Cost Proxy

## 1. Little's Law & Gables Roofline
- Minimum outstanding transactions to saturate peak bandwidth:
  `M_out_min = ceil(BW_peak * T_RTT / B_burst)`
- Static Gables/Roofline ridge point: `OI_ridge = Peak_Compute_Ops_s / Peak_Bus_BW_B_s`.

## 2. Four-Quadrant Orthogonal Time Attribution
For every initiator, total active wall-clock time decomposes orthogonally:
`rho_compute + rho_transfer + rho_contention + rho_outstanding_stall = 1.0`

## 3. Discrete Phase Diagram & Regime Classification
Across discrete bus widths `W in {32, 64, 128, 256, 512}` bits and compute scaling factors, evaluate doubling elasticity `Delta_BW = ln(TP(2W) / TP(W)) / ln(2)`:
- **Outstanding-Latency-Bound**: `rho_outstanding_stall >= 0.35` (or `max_outstanding < M_out_min` and stall dominates).
- **Bandwidth-Bound**: `Delta_BW >= 0.35` or `(rho_transfer + rho_contention) >= 0.50`.
- **Compute-Bound**: `rho_compute > 0.50` and `Delta_BW < 0.35`.

## 4. Normalized Hardware Cost Proxy
Without an external foundry calibration YAML, hardware cost is strictly reported as a dimensionless **Normalized Hardware Cost Proxy** combining:
- Topology wiring complexity (`SharedBus < Hierarchical < Crossbar`) scaled by `bus_width_bits` and `num_masters * num_slaves`,
- Ingress FIFO & bridge SRAM bit storage,
- Frequency super-linear penalty `(freq_mhz / 1000.0)^1.4`,
- CIM macro array bit capacity.
