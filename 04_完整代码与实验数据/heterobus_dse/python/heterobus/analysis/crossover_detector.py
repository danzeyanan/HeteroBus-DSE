"""Discrete Bandwidth / Compute / Memory / Outstanding-Latency Crossover Phase Diagram Analyzer."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, cast

from heterobus.engine_client.systemc_pool import PersistentSystemCPool
from heterobus.schemas.architecture import ArchitectureSpec
from heterobus.schemas.mapping import SimulationRequest
from heterobus.schemas.workload import WorkloadSpec


@dataclass(frozen=True)
class PhaseCell:
    bus_width_bits: int
    compute_scale: float
    throughput_gbps: float
    delta_bw_elasticity: float
    rho_compute: float
    rho_transfer: float
    rho_contention: float
    rho_outstanding_stall: float
    rho_arb_wait: float
    rho_bus_xfer: float
    rho_memory: float
    rho_resp_wait: float
    regime: str  # "Bandwidth-Bound" | "Compute-Bound" | "Outstanding-Latency-Bound" | "Memory-Bound"


def sweep_crossover_phase_diagram(
    base_arch: ArchitectureSpec,
    base_workload: WorkloadSpec,
    pool: PersistentSystemCPool,
    widths: list[int] | None = None,
    compute_scales: list[float] | None = None,
) -> list[PhaseCell]:
    """Sweep discrete bus widths x compute scales to classify regimes and dynamic crossover."""
    width_list = widths or [32, 64, 128, 256, 512]
    scale_list = compute_scales or [0.25, 0.5, 1.0, 2.0, 4.0]

    requests: list[SimulationRequest] = []
    grid_keys: list[tuple[int, float]] = []
    for cs in scale_list:
        scaled_tasks = [
            t.model_copy(update={"compute_time_ns": round(t.compute_time_ns * cs, 2)})
            for t in base_workload.tasks
        ]
        wl = base_workload.model_copy(update={"tasks": scaled_tasks})
        for w in width_list:
            if w not in (32, 64, 128, 256, 512):
                raise ValueError(f"Unsupported bus_width_bits in crossover sweep: {w}")
            arch = base_arch.model_copy(deep=True)
            arch.bus_width_bits = cast(Literal[32, 64, 128, 256, 512], w)
            requests.append(SimulationRequest(architecture=arch, workload=wl))
            grid_keys.append((w, cs))

    results = pool.run_batch(requests)
    for res in results:
        if res.status != "ok":
            raise RuntimeError(
                f"Crossover sweep simulation failed with status={res.status}: {res.error_message}"
            )
    tp_map: dict[tuple[int, float], float] = {
        k: r.system_throughput_gbps for k, r in zip(grid_keys, results)
    }

    cells: list[PhaseCell] = []
    for (w, cs), res in zip(grid_keys, results):
        tot_comp = sum(m.compute_time_ps for m in res.masters.values())
        tot_ost = sum(m.outstanding_stall_ps for m in res.masters.values())
        tot_arb = sum(m.arb_wait_time_ps for m in res.masters.values())
        tot_bx = sum(m.bus_xfer_time_ps for m in res.masters.values())
        tot_mem = sum(m.memory_time_ps for m in res.masters.values())
        tot_rw = sum(m.resp_wait_time_ps for m in res.masters.values())
        if (tot_arb + tot_bx + tot_mem + tot_rw) > 0:
            tot_xfer = tot_bx + tot_mem
            tot_cont = tot_arb + tot_rw
            denom = float(max(1, tot_comp + tot_ost + tot_arb + tot_bx + tot_mem + tot_rw))
        else:
            tot_xfer = sum(m.transfer_time_ps for m in res.masters.values())
            tot_cont = sum(m.contention_time_ps for m in res.masters.values())
            tot_arb = tot_cont
            tot_bx = tot_xfer
            denom = float(max(1, tot_comp + tot_xfer + tot_cont + tot_ost))

        rho_c = tot_comp / denom
        rho_t = tot_xfer / denom
        rho_ct = tot_cont / denom
        rho_os = tot_ost / denom
        rho_aw = tot_arb / denom
        rho_bx = tot_bx / denom
        rho_mem = tot_mem / denom
        rho_rw = tot_rw / denom

        # Discrete doubling elasticity Delta_BW = ln(TP(2W)/TP(W)) / ln(2)
        next_w = w * 2
        if (next_w, cs) in tp_map and tp_map[(w, cs)] > 1e-9:
            delta_bw = math.log(max(tp_map[(next_w, cs)], 1e-9) / tp_map[(w, cs)]) / math.log(2.0)
        elif (w // 2, cs) in tp_map and tp_map[(w // 2, cs)] > 1e-9:
            delta_bw = math.log(max(tp_map[(w, cs)], 1e-9) / tp_map[(w // 2, cs)]) / math.log(2.0)
        else:
            delta_bw = 0.0

        if rho_os >= 0.35:
            regime = "Outstanding-Latency-Bound"
        elif rho_mem >= 0.40 and delta_bw < 0.25:
            regime = "Memory-Bound"
        elif delta_bw >= 0.30 or (rho_bx + rho_ct) >= 0.50:
            regime = "Bandwidth-Bound"
        else:
            regime = "Compute-Bound"

        cells.append(
            PhaseCell(
                bus_width_bits=w,
                compute_scale=cs,
                throughput_gbps=res.system_throughput_gbps,
                delta_bw_elasticity=delta_bw,
                rho_compute=rho_c,
                rho_transfer=rho_t,
                rho_contention=rho_ct,
                rho_outstanding_stall=rho_os,
                rho_arb_wait=rho_aw,
                rho_bus_xfer=rho_bx,
                rho_memory=rho_mem,
                rho_resp_wait=rho_rw,
                regime=regime,
            )
        )
    return cells
