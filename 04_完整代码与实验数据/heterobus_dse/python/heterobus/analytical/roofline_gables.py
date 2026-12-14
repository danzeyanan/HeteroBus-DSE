"""Gables / Roofline static crossover solver for heterogeneous SoCs."""

from __future__ import annotations

from dataclasses import dataclass

from heterobus.schemas.architecture import ArchitectureSpec


@dataclass(frozen=True)
class GablesPoint:
    peak_compute_gops: float
    peak_bus_bw_gbps: float
    ridge_oi_ops_per_byte: float
    workload_oi_ops_per_byte: float
    attainable_gops: float
    static_regime: str


def compute_gables_ridge(
    arch: ArchitectureSpec,
    total_ops: float,
    total_bytes: int,
    fallback_compute_gops: float = 200.0,
) -> GablesPoint:
    """Compute static Gables/Roofline ridge point for the heterogeneous SoC."""
    peak_gops = 0.0
    for m in arch.masters:
        if m.kind == "CIM" and m.cim_macro is not None:
            peak_gops += m.cim_macro.peak_ops_per_sec / 1e9
        elif m.kind == "VPU":
            # 16-lane FP16/INT8 SIMD VPU at bus frequency
            peak_gops += (32.0 * arch.bus_freq_mhz) / 1000.0
        else:
            peak_gops += (4.0 * arch.bus_freq_mhz) / 1000.0
    if peak_gops <= 0.0:
        peak_gops = fallback_compute_gops

    peak_bw = arch.peak_bw_gbps
    if arch.topology == "crossbar":
        peak_bw *= max(1, min(len(arch.masters), len(arch.slaves)))

    ridge_oi = peak_gops / max(peak_bw, 1e-9)
    oi = total_ops / max(float(total_bytes), 1.0)
    attainable = min(peak_gops, peak_bw * oi)
    regime = "Bandwidth-Bound" if oi < ridge_oi else "Compute-Bound"
    return GablesPoint(
        peak_compute_gops=peak_gops,
        peak_bus_bw_gbps=peak_bw,
        ridge_oi_ops_per_byte=ridge_oi,
        workload_oi_ops_per_byte=oi,
        attainable_gops=attainable,
        static_regime=regime,
    )
