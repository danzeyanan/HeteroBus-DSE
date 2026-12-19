"""Tri-party Differential Parity Verifier (SystemC AT vs Analytical vs SimPy)."""

from __future__ import annotations

from dataclasses import dataclass

from heterobus.analytical.axi_formulas import zero_contention_transfer_latency_ps
from heterobus.engine_client.systemc_pool import PersistentSystemCPool
from heterobus.oracles.simpy_reference_bus import run_aligned_simpy_bus
from heterobus.schemas.mapping import SimulationRequest


@dataclass(frozen=True)
class ParityReport:
    analytical_total_ps: int
    systemc_at_total_ps: int
    simpy_total_ps: int
    max_abs_err_sc_vs_analytical_ps: int
    max_abs_err_simpy_vs_analytical_ps: int
    passed: bool


def verify_zero_contention_parity(
    req: SimulationRequest,
    pool: PersistentSystemCPool,
) -> ParityReport:
    """Verify exact 0-ps parity between Analytical, SystemC AT, and SimPy."""
    req_rec = req.model_copy(deep=True)
    req_rec.options.record_tx_details = True
    req_rec.architecture.tlm_mode = "TLM_AT"

    sc_res = pool.run(req_rec)
    sp_res = run_aligned_simpy_bus(req_rec)

    slaves = {s.id: s for s in req_rec.architecture.slaves}
    analytical_total = 0
    for task in req_rec.workload.tasks:
        eff_sid = req_rec.mapping.slave_overrides.get(task.slave_id, task.slave_id)
        eff_base = task.base_addr
        if task.slave_id in req_rec.mapping.slave_overrides and task.slave_id in slaves:
            orig_s = slaves[task.slave_id]
            new_s = slaves[eff_sid]
            if orig_s.base_addr <= eff_base < orig_s.base_addr + orig_s.size_bytes:
                offset = eff_base - orig_s.base_addr
                if offset < new_s.size_bytes:
                    eff_base = new_s.base_addr + offset
        t_ps, _ = zero_contention_transfer_latency_ps(
            arch=req_rec.architecture,
            slave=slaves[eff_sid],
            op=task.op,
            base_addr=eff_base,
            total_bytes=task.total_bytes,
            max_outstanding=1,
        )
        analytical_total += t_ps + round(task.compute_time_ns * 1000.0)

    err_sc = abs(sc_res.total_sim_time_ps - analytical_total)
    err_sp = abs(sp_res.total_sim_time_ps - analytical_total)
    return ParityReport(
        analytical_total_ps=analytical_total,
        systemc_at_total_ps=sc_res.total_sim_time_ps,
        simpy_total_ps=sp_res.total_sim_time_ps,
        max_abs_err_sc_vs_analytical_ps=err_sc,
        max_abs_err_simpy_vs_analytical_ps=err_sp,
        passed=(sc_res.status == "ok" and sp_res.status == "ok" and err_sc == 0 and err_sp == 0),
    )
