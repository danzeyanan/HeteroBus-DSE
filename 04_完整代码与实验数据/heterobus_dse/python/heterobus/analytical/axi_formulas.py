"""Exact AXI4 Read/Write asymmetric analytical formulas, 4KB burst splitting, and Little's Law."""

from __future__ import annotations

import math
from dataclasses import dataclass

from heterobus.schemas.architecture import ArchitectureSpec, SlaveConfig


@dataclass(frozen=True)
class Axi4Burst:
    addr: int
    size_bytes: int
    n_beats: int


def clk_period_ps(freq_mhz: float) -> int:
    return round(1_000_000.0 / freq_mhz)


def split_axi4_bursts(
    base_addr: int,
    total_bytes: int,
    beat_bytes: int,
    max_burst_beats: int,
) -> list[Axi4Burst]:
    """Deterministically split a transfer by AXI4 4KB page boundaries and max_burst_beats."""
    if total_bytes <= 0 or beat_bytes <= 0 or max_burst_beats <= 0:
        raise ValueError("total_bytes, beat_bytes, and max_burst_beats must be positive.")
    max_burst_bytes = max_burst_beats * beat_bytes
    bursts: list[Axi4Burst] = []
    addr = base_addr
    remaining = total_bytes
    while remaining > 0:
        bytes_to_4k = 4096 - (addr % 4096)
        chunk = min(remaining, bytes_to_4k, max_burst_bytes)
        n_beats = math.ceil(chunk / beat_bytes)
        bursts.append(Axi4Burst(addr=addr, size_bytes=chunk, n_beats=n_beats))
        addr += chunk
        remaining -= chunk
    return bursts


def zero_contention_burst_latency_ps(
    op: str,
    n_beats: int,
    t_clk_ps: int,
    target_latency_ps: int,
    c_arb_cycles: int = 1,
    c_addr_cycles: int = 1,
    c_bresp_cycles: int = 1,
) -> int:
    """Exact AXI4 asymmetric zero-contention latency for a single burst in integer picoseconds."""
    if op == "READ":
        # AR (arb + addr) -> Target read access -> R data beats
        return (c_arb_cycles + c_addr_cycles) * t_clk_ps + target_latency_ps + n_beats * t_clk_ps
    if op == "WRITE":
        # AW + W (arb + addr + beats) -> Target write access -> B response
        return (
            (c_arb_cycles + c_addr_cycles + n_beats) * t_clk_ps
            + target_latency_ps
            + c_bresp_cycles * t_clk_ps
        )
    raise ValueError(f"Unsupported AXI4 op: {op}")


def slave_zero_contention_latency_ps(slave: SlaveConfig, op: str) -> int:
    if slave.kind == "SimpleSRAM":
        lat_ns = slave.read_latency_ns if op == "READ" else slave.write_latency_ns
        return round(lat_ns * 1000.0)
    # BankedDRAM cold row access = tRCD + tCAS
    return round((slave.t_rcd_ns + slave.t_cas_ns) * 1000.0)


def zero_contention_transfer_latency_ps(
    arch: ArchitectureSpec,
    slave: SlaveConfig,
    op: str,
    base_addr: int,
    total_bytes: int,
    max_outstanding: int = 1,
) -> tuple[int, list[Axi4Burst]]:
    """Compute exact zero-contention total time for a single master transfer (serialized if M_out=1)."""
    t_clk = arch.clk_period_ps
    bursts = split_axi4_bursts(base_addr, total_bytes, arch.beat_bytes, arch.max_burst_beats)
    t_target = slave_zero_contention_latency_ps(slave, op)
    if max_outstanding <= 1:
        total_ps = sum(
            zero_contention_burst_latency_ps(
                op=op,
                n_beats=b.n_beats,
                t_clk_ps=t_clk,
                target_latency_ps=t_target,
                c_arb_cycles=arch.c_arb_cycles,
                c_addr_cycles=arch.c_addr_cycles,
                c_bresp_cycles=arch.c_bresp_cycles,
            )
            for b in bursts
        )
        return total_ps, bursts
    # Pipelined lower-bound estimate when max_outstanding > 1
    first_lat = zero_contention_burst_latency_ps(
        op=op,
        n_beats=bursts[0].n_beats,
        t_clk_ps=t_clk,
        target_latency_ps=t_target,
        c_arb_cycles=arch.c_arb_cycles,
        c_addr_cycles=arch.c_addr_cycles,
        c_bresp_cycles=arch.c_bresp_cycles,
    )
    extra_beats = sum(b.n_beats for b in bursts[1:])
    return first_lat + extra_beats * t_clk, bursts


def littles_law_min_outstanding(
    peak_bw_gbps: float,
    rtt_ps: int,
    burst_bytes: int,
) -> int:
    """Minimum outstanding transactions required by Little's Law to saturate peak bus bandwidth."""
    if burst_bytes <= 0 or rtt_ps <= 0 or peak_bw_gbps <= 0.0:
        return 1
    # BW (B/ps) = peak_bw_gbps * 1e9 / 1e12 = peak_bw_gbps * 1e-3
    bytes_in_flight = (peak_bw_gbps * 1e-3) * float(rtt_ps)
    return max(1, math.ceil(bytes_in_flight / float(burst_bytes)))


def analytical_feasibility_upper_bound(
    arch: ArchitectureSpec,
    total_bytes: int,
    min_throughput_gbps: float = 0.0,
    max_cpu_latency_ns: float | None = None,
) -> tuple[bool, str]:
    """Fidelity-0 analytical upper-bound pruning (never prunes on contention)."""
    peak_bw = arch.peak_bw_gbps
    if arch.topology == "crossbar":
        peak_bw *= min(len(arch.masters), len(arch.slaves))
    if peak_bw < min_throughput_gbps:
        return False, f"Peak analytical BW {peak_bw:.2f} GB/s < floor {min_throughput_gbps:.2f} GB/s"
    if max_cpu_latency_ns is not None and arch.slaves:
        t_min_ps = zero_contention_burst_latency_ps(
            op="READ",
            n_beats=1,
            t_clk_ps=arch.clk_period_ps,
            target_latency_ps=slave_zero_contention_latency_ps(arch.slaves[0], "READ"),
            c_arb_cycles=arch.c_arb_cycles,
            c_addr_cycles=arch.c_addr_cycles,
            c_bresp_cycles=arch.c_bresp_cycles,
        )
        if t_min_ps / 1000.0 > max_cpu_latency_ns:
            return False, (
                f"Zero-contention 1-beat latency {t_min_ps / 1000.0:.2f} ns "
                f"> deadline {max_cpu_latency_ns:.2f} ns"
            )
    if total_bytes <= 0:
        return False, "Total workload bytes must be positive"
    return True, "feasible"
