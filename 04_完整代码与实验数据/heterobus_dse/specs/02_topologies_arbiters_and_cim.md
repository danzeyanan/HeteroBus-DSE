# Spec 02: Topologies, 6 Arbiters & Capacity-Constrained CIM Tiling

## 1. Three Bus Topologies
1. **SharedBusAT**: Single shared interconnect. Supports `split_rw_channels=true` (independent AR/R and AW/W/B arbiters) or unified single-channel arbitration.
2. **CrossbarAT**: Per-slave independent arbiter and output queue. Non-conflicting masters targeting distinct slaves execute concurrently with zero inter-slave contention.
3. **HierarchicalBusAT**: Two-tier interconnect with `BusBridgeAT` connecting a local bus (`local_width_bits`, `local_freq_mhz`) to a backbone bus (`backbone_width_bits`, `backbone_freq_mhz`):
   - CDC sync latency: `bridge_cdc_cycles * T_dst_clk_ps` (default 2 cycles).
   - **Upsizer / Downsizer Beat Packing**: Store-and-forward packing collects `ratio = ceil(wide_bytes / narrow_bytes)` narrow beats before issuing a wide beat on the upper tier, preserving exact byte conservation and deterministic bridge latency.

## 2. Six Pluggable Arbiters (`IArbiter`)
1. `FP` (Fixed Priority): Highest static priority wins; deterministic master-ID tie-break.
2. `RR` (Round-Robin): Rotating grant pointer after each served request.
3. `WRR` (Weighted Round-Robin): Per-master burst credit weights.
4. `DRR` (Deficit Round-Robin, Shreedhar & Varghese O(1)): Byte-level deficit counter incremented by `quantum_bytes * weight` per round, guaranteeing `< 1%` bandwidth fairness error under variable-length bursts.
5. `TDMA`: Fixed time-division slots per master; tracks wasted empty-slot cycles.
6. `AXI4_QOS`: Priority by transaction `qos` (0..15) with configurable `aging_threshold_cycles` to prevent low-QoS starvation.

## 3. Memory Targets & Capacity-Constrained CIM
- **SimpleSRAM**: Constant read/write access latency in integer picoseconds.
- **BankedDRAM**: `num_banks`, `row_size_bytes`, `open_page` / `closed_page` policy, `tRP`, `tRCD`, `tCAS` row-hit vs row-conflict timing.
- **CIM Macro Capacity Tiling**: `total_weight_capacity_bytes = (rows * cols * weight_bits * num_macros) / 8`. When an NN layer's weight exceeds `total_weight_capacity_bytes`, `WorkloadDAGCompiler` splits the layer into `ceil(W_layer / C_CIM)` tiles and injects real off-chip weight-reload AXI bursts onto the bus.
