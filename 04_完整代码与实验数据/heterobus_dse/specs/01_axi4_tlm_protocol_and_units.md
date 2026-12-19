# Spec 01: AXI4 TLM-2.0 Protocol Semantics & Integer Picosecond Timebase

## 1. Integer Picosecond Timebase
- Clock period: `T_clk_ps = round(1_000_000.0 / freq_mhz)` (integer `uint64_t` picoseconds; rejects non-finite or non-positive frequencies).
- All SystemC `sc_time` delays use exact integer conversion (`sc_time_to_ps` via `sc_time(1, SC_PS).value()`) and analytical formulas operate on integer picoseconds (`SC_PS`), guaranteeing 0-ps rounding drift between C++ SystemC AT, Python Analytical Oracle, and SimPy Reference Oracle.

## 2. AXI4 4KB Boundary & Max-Burst Splitting
- An initiator transfer `(base_addr, total_bytes)` with bus width `beat_bytes = bus_width_bits / 8` and `max_burst_beats` (1..256) is split deterministically into AXI4 bursts:
  1. Remaining bytes to next 4KB boundary: `bytes_to_4k = 4096 - (addr % 4096)`.
  2. Max bytes per burst: `max_burst_bytes = max_burst_beats * beat_bytes`.
  3. Sub-burst size: `chunk = min(remaining, bytes_to_4k, max_burst_bytes)`.
  4. Number of beats: `n_beats = ceil(chunk / beat_bytes)`.

## 3. AXI4 Read vs Write Timing Asymmetry (Zero-Contention Reference)
- **Read Transaction** (`AR -> Target -> R`):
  - `T_read_ps = (C_arb + C_addr) * T_clk_ps + T_target_read_ps + n_beats * T_clk_ps`
  - Channel occupancy: AR channel occupies `C_addr * T_clk_ps`, R data channel occupies `n_beats * T_clk_ps`.
- **Write Transaction** (`AW + W -> Target -> B`):
  - `T_write_ps = (C_arb + C_addr + n_beats) * T_clk_ps + T_target_write_ps + C_bresp * T_clk_ps`
  - Channel occupancy: AW+W occupies `(C_addr + n_beats) * T_clk_ps`, B channel occupies `C_bresp * T_clk_ps`.
- Default handshake constants: `C_arb = 1`, `C_addr = 1`, `C_bresp = 1` cycles.

## 4. TLM-2.0 4-Phase AT vs LT Dual Mode
- **AT Mode (`TLM_AT`)**: Full `BEGIN_REQ -> END_REQ -> BEGIN_RESP -> END_RESP` via `nb_transport_fw` / `nb_transport_bw` with bounded ingress FIFO backpressure (`END_REQ` delayed when FIFO is full), length-aware overflow-safe address decoding (`TLM_ADDRESS_ERROR_RESPONSE`), and payload refcount retention across initiator callbacks.
- **LT Mode (`TLM_LT`)**: `b_transport` with `tlm_quantumkeeper` (records trace/tx_records and address errors without bus queuing contention; serves strictly as speedup & accuracy-loss baseline, never for topology pruning).
