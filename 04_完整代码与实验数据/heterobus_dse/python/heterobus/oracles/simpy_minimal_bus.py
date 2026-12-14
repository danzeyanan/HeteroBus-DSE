"""Minimal SimPy Shared-Bus Reference Oracle (<200 LoC) for M1 parity & speedup benchmarking."""

from __future__ import annotations

import time
from collections.abc import Generator
from dataclasses import dataclass
from typing import Any

import simpy

from heterobus.analytical.axi_formulas import (
    slave_zero_contention_latency_ps,
    split_axi4_bursts,
    zero_contention_burst_latency_ps,
)
from heterobus.schemas.mapping import SimulationRequest
from heterobus.schemas.result import MasterMetrics, SimulationResult, TxDetail


@dataclass
class _TxStat:
    latencies_ps: list[int]
    total_bytes: int = 0
    compute_ps: int = 0
    transfer_ps: int = 0
    contention_ps: int = 0


def run_minimal_simpy_bus(req: SimulationRequest) -> SimulationResult:
    """Minimal shared-bus SimPy baseline (strictly <200 LoC) with exact integer-ps AXI4 R/W timing."""
    t0 = time.perf_counter()
    arch = req.architecture
    t_clk = arch.clk_period_ps
    env = simpy.Environment()

    if arch.arbiter == "FP":
        bus_rd: simpy.Resource = simpy.PriorityResource(env, capacity=1)
        bus_wr: simpy.Resource = (
            simpy.PriorityResource(env, capacity=1) if arch.split_rw_channels else bus_rd
        )
    else:
        bus_rd = simpy.Resource(env, capacity=1)
        bus_wr = simpy.Resource(env, capacity=1) if arch.split_rw_channels else bus_rd

    masters = {m.id: m for m in arch.masters}
    slaves = {s.id: s for s in arch.slaves}
    stats = {m.id: _TxStat(latencies_ps=[]) for m in arch.masters}
    done_events: dict[str, simpy.Event] = {t.id: env.event() for t in req.workload.tasks}
    tx_records: list[TxDetail] = []

    def _run_task(task_idx: int) -> Generator[simpy.Event, Any, None]:
        task = req.workload.tasks[task_idx]
        if task.deps:
            yield simpy.AllOf(env, [done_events[d] for d in task.deps])

        m_id = req.mapping.master_overrides.get(task.master_id, task.master_id)
        s_id = req.mapping.slave_overrides.get(task.slave_id, task.slave_id)
        master = masters[m_id]
        slave = slaves[s_id]
        t_target = slave_zero_contention_latency_ps(slave, task.op)
        bursts = split_axi4_bursts(task.base_addr, task.total_bytes, arch.beat_bytes, arch.max_burst_beats)
        res = bus_rd if task.op == "READ" else bus_wr

        for b in bursts:
            issue_ps = int(env.now)
            req_ctx = (
                res.request(priority=-master.priority)
                if isinstance(res, simpy.PriorityResource)
                else res.request()
            )
            with req_ctx as token:
                yield token
                grant_ps = int(env.now)
                contention_ps = grant_ps - issue_ps
                burst_lat = zero_contention_burst_latency_ps(
                    op=task.op,
                    n_beats=b.n_beats,
                    t_clk_ps=t_clk,
                    target_latency_ps=t_target,
                    c_arb_cycles=arch.c_arb_cycles,
                    c_addr_cycles=arch.c_addr_cycles,
                    c_bresp_cycles=arch.c_bresp_cycles,
                )
                yield env.timeout(burst_lat)
                complete_ps = int(env.now)

            st = stats[m_id]
            st.latencies_ps.append(complete_ps - issue_ps)
            st.total_bytes += b.size_bytes
            st.transfer_ps += burst_lat
            st.contention_ps += contention_ps
            if req.options.record_tx_details and len(tx_records) < req.options.max_tx_details:
                tx_records.append(
                    TxDetail(
                        task_id=task.id,
                        master_id=m_id,
                        slave_id=s_id,
                        op=task.op,
                        addr=b.addr,
                        bytes=b.size_bytes,
                        beats=b.n_beats,
                        issue_ps=issue_ps,
                        complete_ps=complete_ps,
                        latency_ps=complete_ps - issue_ps,
                        contention_ps=contention_ps,
                        target_ps=t_target,
                        bridge_ps=0,
                    )
                )

        comp_ps = round(task.compute_time_ns * 1000.0)
        if comp_ps > 0:
            yield env.timeout(comp_ps)
            stats[m_id].compute_ps += comp_ps
        done_events[task.id].succeed()

    for idx in range(len(req.workload.tasks)):
        env.process(_run_task(idx))
    env.run()

    total_ps = int(env.now)
    total_bytes = sum(s.total_bytes for s in stats.values())
    total_tx = sum(len(s.latencies_ps) for s in stats.values())
    sys_tp = (total_bytes / (total_ps / 1e12)) / 1e9 if total_ps > 0 else 0.0

    m_metrics: dict[str, MasterMetrics] = {}
    for m in arch.masters:
        st = stats[m.id]
        lats_ns = sorted(x / 1000.0 for x in st.latencies_ps)
        denom = max(1, st.compute_ps + st.transfer_ps + st.contention_ps)
        def _pct(q: float) -> float:
            return lats_ns[min(len(lats_ns) - 1, int(q * (len(lats_ns) - 1)))] if lats_ns else 0.0
        m_metrics[m.id] = MasterMetrics(
            master_id=m.id,
            kind=m.kind,
            transactions=len(lats_ns),
            total_bytes=st.total_bytes,
            throughput_gbps=(st.total_bytes / (total_ps / 1e12)) / 1e9 if total_ps > 0 else 0.0,
            avg_latency_ns=sum(lats_ns) / len(lats_ns) if lats_ns else 0.0,
            p50_latency_ns=_pct(0.50),
            p95_latency_ns=_pct(0.95),
            p99_latency_ns=_pct(0.99),
            max_latency_ns=lats_ns[-1] if lats_ns else 0.0,
            compute_time_ps=st.compute_ps,
            transfer_time_ps=st.transfer_ps,
            contention_time_ps=st.contention_ps,
            outstanding_stall_ps=0,
            rho_compute=st.compute_ps / denom,
            rho_transfer=st.transfer_ps / denom,
            rho_contention=st.contention_ps / denom,
            rho_outstanding_stall=0.0,
        )

    return SimulationResult(
        status="ok",
        tlm_mode="SIMPY_MINIMAL",
        total_sim_time_ps=total_ps,
        wall_time_ms=(time.perf_counter() - t0) * 1000.0,
        total_transactions=total_tx,
        total_bytes=total_bytes,
        system_throughput_gbps=sys_tp,
        bus_utilization=min(1.0, sys_tp / max(arch.peak_bw_gbps, 1e-9)),
        masters=m_metrics,
        tx_records=tx_records,
    )
