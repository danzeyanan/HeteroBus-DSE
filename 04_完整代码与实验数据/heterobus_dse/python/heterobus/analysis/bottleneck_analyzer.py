"""Six-state orthogonal time attribution and structured bottleneck diagnostic engine."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from heterobus.schemas.architecture import ArchitectureSpec
from heterobus.schemas.result import SimulationResult


@dataclass(frozen=True)
class BottleneckDiagnosis:
    dominant_regime: str
    system_throughput_gbps: float
    bus_utilization: float
    cpu_p99_latency_ns: float
    cim_weight_reload_ratio: float
    dram_row_conflict_rate: float
    quadrants: dict[str, float]
    root_causes: list[str]
    recommended_actions: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def diagnose_bottlenecks(
    arch: ArchitectureSpec,
    res: SimulationResult,
) -> BottleneckDiagnosis:
    """Compute 6-state orthogonal wall-clock breakdown and actionable root-cause diagnosis."""
    tot_comp = sum(m.compute_time_ps for m in res.masters.values())
    tot_ost = sum(m.outstanding_stall_ps for m in res.masters.values())

    has_six_state = any(
        (m.arb_wait_time_ps + m.bus_xfer_time_ps + m.memory_time_ps + m.resp_wait_time_ps) > 0
        for m in res.masters.values()
    )
    if has_six_state:
        tot_arb = sum(m.arb_wait_time_ps for m in res.masters.values())
        tot_bx = sum(m.bus_xfer_time_ps for m in res.masters.values())
        tot_mem = sum(m.memory_time_ps for m in res.masters.values())
        tot_rw = sum(m.resp_wait_time_ps for m in res.masters.values())
        tot_xfer = tot_bx + tot_mem
        tot_cont = tot_arb + tot_rw
        denom = float(max(1, tot_comp + tot_ost + tot_arb + tot_bx + tot_mem + tot_rw))
    else:
        tot_xfer = sum(m.transfer_time_ps for m in res.masters.values())
        tot_cont = sum(m.contention_time_ps for m in res.masters.values())
        tot_arb = tot_cont
        tot_bx = tot_xfer
        tot_mem = 0
        tot_rw = 0
        denom = float(max(1, tot_comp + tot_xfer + tot_cont + tot_ost))

    q = {
        "rho_compute": tot_comp / denom,
        "rho_transfer": tot_xfer / denom,
        "rho_contention": tot_cont / denom,
        "rho_outstanding_stall": tot_ost / denom,
        "rho_arb_wait": tot_arb / denom,
        "rho_bus_xfer": tot_bx / denom,
        "rho_memory": tot_mem / denom,
        "rho_resp_wait": tot_rw / denom,
    }

    cpu_m = next((m for m in res.masters.values() if m.kind == "CPU"), None)
    cpu_p99 = cpu_m.p99_latency_ns if (cpu_m and cpu_m.transactions > 0) else 0.0

    dram_total = res.dram_row_hits + res.dram_row_conflicts
    dram_conflict_rate = (res.dram_row_conflicts / float(dram_total)) if dram_total > 0 else 0.0

    # Classify dominant bottleneck regime across 6-state attribution
    if q["rho_outstanding_stall"] >= 0.35:
        regime = "Outstanding-Latency-Bound"
    elif q["rho_memory"] >= 0.35 and q["rho_memory"] >= (q["rho_bus_xfer"] + q["rho_arb_wait"]):
        regime = "Memory-Bound"
    elif (q["rho_transfer"] + q["rho_contention"]) >= 0.50:
        regime = "Bandwidth-Bound"
    else:
        regime = "Compute-Bound"

    root_causes: list[str] = []
    actions: list[str] = []

    if q["rho_contention"] >= 0.15:
        root_causes.append(
            f"High interconnect queuing contention ({q['rho_contention']*100:.1f}% of active time)"
        )
        if arch.topology == "shared_bus":
            actions.append("Upgrade topology from shared_bus to hierarchical_bus or crossbar")
        if arch.arbiter in ("RR", "TDMA"):
            actions.append("Switch arbiter to DRR or AXI4_QOS with aging to protect tail latency")

    if q["rho_memory"] >= 0.30:
        root_causes.append(
            f"Memory controller queuing & row access bottleneck ({q['rho_memory']*100:.1f}% of active time)"
        )
        actions.append("Increase CIM on-chip macros or memory port bandwidth / open-page locality")

    if q["rho_outstanding_stall"] >= 0.25:
        root_causes.append(
            f"Little's Law concurrency stall ({q['rho_outstanding_stall']*100:.1f}% waiting on Outstanding IDs)"
        )
        actions.append("Increase master max_outstanding depth and ingress_fifo_depth")

    if res.cim_weight_reload_ratio >= 0.35:
        root_causes.append(
            f"CIM weight-reloading dominates bus traffic ({res.cim_weight_reload_ratio*100:.1f}% of bytes)"
        )
        actions.append("Increase CIM num_macros or array size to reduce off-chip weight tiling")

    if q["rho_bus_xfer"] >= 0.40 and arch.bus_width_bits < 256:
        root_causes.append(
            f"Data transfer beats saturate narrow {arch.bus_width_bits}-bit bus"
        )
        actions.append(f"Widen bus_width_bits from {arch.bus_width_bits} to {min(512, arch.bus_width_bits * 2)}")

    if cpu_p99 > 150.0:
        root_causes.append(f"Elevated CPU P99 tail latency ({cpu_p99:.1f} ns)")
        actions.append("Prioritize CPU via AXI4_QOS/FP or isolate CPU on hierarchical local bus")

    if not root_causes:
        root_causes.append("Balanced compute and interconnect utilization")
        actions.append("Fine-tune frequency and bus width along Pareto knee-point")

    return BottleneckDiagnosis(
        dominant_regime=regime,
        system_throughput_gbps=res.system_throughput_gbps,
        bus_utilization=res.bus_utilization,
        cpu_p99_latency_ns=cpu_p99,
        cim_weight_reload_ratio=res.cim_weight_reload_ratio,
        dram_row_conflict_rate=dram_conflict_rate,
        quadrants=q,
        root_causes=root_causes,
        recommended_actions=actions,
    )
