"""SimPy Shared-Bus Reference Oracle (split req/resp, memory port/bank contention, FP/RR)."""

from __future__ import annotations

import math
import time
from collections.abc import Generator
from dataclasses import dataclass
from typing import Any

import simpy

from heterobus.analytical.axi_formulas import split_axi4_bursts
from heterobus.schemas.architecture import SlaveConfig
from heterobus.schemas.mapping import SimulationRequest
from heterobus.schemas.result import MasterMetrics, SimulationResult, TxDetail


@dataclass
class _TxStat:
    latencies_ps: list[int]
    total_bytes: int = 0
    compute_ps: int = 0
    transfer_ps: int = 0
    contention_ps: int = 0
    memory_ps: int = 0


class _SimpyMemoryModel:
    def __init__(self, env: simpy.Environment, spec: SlaveConfig) -> None:
        self.env = env
        self.spec = spec
        self.open_row = [-1] * max(1, spec.num_banks)
        self.bank_busy_until = [0] * max(1, spec.num_banks)
        self.port_busy_until = [0] * max(1, spec.num_ports)
        self.total_accesses = 0
        self.row_hits = 0
        self.row_conflicts = 0
        self.mem_clk_ps = round(1_000_000.0 / spec.mem_freq_mhz)
        self.port_beat_bytes = max(1, spec.port_width_bits // 8)

    def access(self, addr: int, size_bytes: int, is_write: bool) -> Generator[simpy.Event, Any, tuple[int, int]]:
        port_id = min(range(len(self.port_busy_until)), key=lambda p: self.port_busy_until[p])
        self.total_accesses += 1
        now_ps = int(self.env.now)

        if self.spec.kind == "SimpleSRAM":
            bank_id = 0
            lat_ns = self.spec.write_latency_ns if is_write else self.spec.read_latency_ns
            access_ps = round(lat_ns * 1000.0)
        else:
            rel_addr = addr - self.spec.base_addr if addr >= self.spec.base_addr else addr
            row_size = max(256, self.spec.row_size_bytes)
            n_banks = max(1, self.spec.num_banks)
            row_global = rel_addr // row_size
            bank_id = int(row_global % n_banks)
            row_id = int(row_global // n_banks)
            if self.spec.page_policy == "closed_page":
                lat_ns = self.spec.t_rcd_ns + self.spec.t_cas_ns + self.spec.t_rp_ns
                self.row_conflicts += 1
            elif self.open_row[bank_id] == row_id:
                lat_ns = self.spec.t_cas_ns
                self.row_hits += 1
            elif self.open_row[bank_id] < 0:
                lat_ns = self.spec.t_rcd_ns + self.spec.t_cas_ns
                self.open_row[bank_id] = row_id
            else:
                lat_ns = self.spec.t_rp_ns + self.spec.t_rcd_ns + self.spec.t_cas_ns
                self.open_row[bank_id] = row_id
                self.row_conflicts += 1
            access_ps = round(lat_ns * 1000.0)

        mem_beats = max(1, math.ceil(size_bytes / self.port_beat_bytes))
        mem_data_ps = mem_beats * self.mem_clk_ps
        if self.spec.kind == "SimpleSRAM":
            mem_start = max(now_ps, self.port_busy_until[port_id])
            mem_done = mem_start + access_ps
            self.port_busy_until[port_id] = mem_done
        else:
            mem_start = max(now_ps, self.bank_busy_until[bank_id], self.port_busy_until[port_id])
            bank_done = mem_start + access_ps
            port_done = mem_start + mem_data_ps
            mem_done = max(bank_done, port_done)
            self.bank_busy_until[bank_id] = mem_done
            self.port_busy_until[port_id] = port_done
        mem_queue_ps = mem_start - now_ps

        wait_ps = mem_done - now_ps
        if wait_ps > 0:
            yield self.env.timeout(wait_ps)
        return mem_queue_ps, mem_done - mem_start


class _DeltaBus:
    """Delta-cycle-accurate bus channel matching SystemC SC_ZERO_TIME simultaneous arbitration."""

    def __init__(self, env: simpy.Environment, is_fp: bool) -> None:
        self.env = env
        self.is_fp = is_fp
        self.busy = False
        self.waiters: list[tuple[int, int, simpy.Event]] = []
        self._seq = 0
        self._kick = env.event()
        self._free = env.event()
        env.process(self._scheduler())

    def acquire(self, priority: int, is_resp: bool = False) -> simpy.Event:
        ev = self.env.event()
        self._seq += 1
        prio_key = -10000 if is_resp else (-priority if self.is_fp else 0)
        self.waiters.append((prio_key, self._seq, ev))
        if not self._kick.triggered:
            self._kick.succeed()
        return ev

    def release(self) -> None:
        self.busy = False
        if not self._free.triggered:
            self._free.succeed()

    def _scheduler(self) -> Generator[simpy.Event, Any, None]:
        while True:
            while not self.waiters:
                yield self._kick
                self._kick = self.env.event()
            while self.busy:
                yield self._free
                self._free = self.env.event()
            # Yield two delta steps so resource-exit wakeups at this timestamp enqueue together
            yield self.env.timeout(0)
            yield self.env.timeout(0)
            if not self.waiters or self.busy:
                continue
            best_idx = min(range(len(self.waiters)), key=lambda i: (self.waiters[i][0], self.waiters[i][1]))
            _, _, ev = self.waiters.pop(best_idx)
            self.busy = True
            ev.succeed()


def run_aligned_simpy_bus(req: SimulationRequest) -> SimulationResult:
    """Semantically aligned SimPy reference oracle for shared_bus (bus released during memory access)."""
    t0 = time.perf_counter()
    arch = req.architecture
    t_clk = arch.clk_period_ps
    env = simpy.Environment()

    is_fp = arch.arbiter == "FP"
    if arch.split_rw_channels:
        ch_rd_req = _DeltaBus(env, is_fp=is_fp)
        ch_wr_req = _DeltaBus(env, is_fp=is_fp)
        ch_rd_resp = _DeltaBus(env, is_fp=False)
        ch_wr_resp = _DeltaBus(env, is_fp=False)
    else:
        shared_bus = _DeltaBus(env, is_fp=is_fp)
        ch_rd_req = shared_bus
        ch_wr_req = shared_bus
        ch_rd_resp = shared_bus
        ch_wr_resp = shared_bus

    masters = {m.id: m for m in arch.masters}
    out_res = {m.id: simpy.Resource(env, capacity=m.max_outstanding) for m in arch.masters}
    mem_models = {s.id: _SimpyMemoryModel(env, s) for s in arch.slaves}
    stats = {m.id: _TxStat(latencies_ps=[]) for m in arch.masters}
    done_events: dict[str, simpy.Event] = {t.id: env.event() for t in req.workload.tasks}
    tx_records: list[TxDetail] = []

    def _run_burst(
        task_id: str,
        m_id: str,
        s_id: str,
        op: str,
        addr: int,
        size_bytes: int,
        n_beats: int,
        priority: int,
    ) -> Generator[simpy.Event, Any, None]:
        req_bus = ch_rd_req if op == "READ" else ch_wr_req
        resp_bus = ch_rd_resp if op == "READ" else ch_wr_resp
        is_write = op == "WRITE"
        mem = mem_models[s_id]
        with out_res[m_id].request() as out_tok:
            yield out_tok
            issue_ps = int(env.now)

            # Request phase on bus (released before memory access!)
            yield req_bus.acquire(priority, is_resp=False)
            grant_ps = int(env.now)
            arb_wait_ps = grant_ps - issue_ps
            req_cycles = arch.c_arb_cycles + arch.c_addr_cycles + (n_beats if is_write else 0)
            req_ps = req_cycles * t_clk
            yield env.timeout(req_ps)
            req_bus.release()

            # Target memory bank/port contention phase
            mem_q_ps, svc_ps = yield env.process(mem.access(addr, size_bytes, is_write))

            # Response phase on bus
            resp_arrive_ps = int(env.now)
            yield resp_bus.acquire(priority, is_resp=True)
            resp_grant_ps = int(env.now)
            resp_wait_ps = resp_grant_ps - resp_arrive_ps
            resp_cycles = arch.c_bresp_cycles if is_write else n_beats
            resp_ps = resp_cycles * t_clk
            yield env.timeout(resp_ps)
            complete_ps = int(env.now)
            resp_bus.release()

            st = stats[m_id]
            st.latencies_ps.append(complete_ps - issue_ps)
            st.total_bytes += size_bytes
            st.transfer_ps += req_ps + resp_ps
            st.memory_ps += mem_q_ps + svc_ps
            st.contention_ps += arb_wait_ps + resp_wait_ps
            if req.options.record_tx_details and len(tx_records) < req.options.max_tx_details:
                tx_records.append(
                    TxDetail(
                        task_id=task_id,
                        master_id=m_id,
                        slave_id=s_id,
                        op=op,
                        addr=addr,
                        bytes=size_bytes,
                        beats=n_beats,
                        issue_ps=issue_ps,
                        complete_ps=complete_ps,
                        latency_ps=complete_ps - issue_ps,
                        contention_ps=arb_wait_ps,
                        target_ps=svc_ps,
                        bridge_ps=0,
                        mem_queue_ps=mem_q_ps,
                        resp_wait_ps=resp_wait_ps,
                    )
                )

    def _run_master_seq(m_id: str, tasks_for_m: list[Any]) -> Generator[simpy.Event, Any, None]:
        master = masters[m_id]
        for task in tasks_for_m:
            if task.deps:
                yield simpy.AllOf(env, [done_events[d] for d in task.deps])
            s_id = req.mapping.slave_overrides.get(task.slave_id, task.slave_id)
            eff_base = task.base_addr
            if task.slave_id in req.mapping.slave_overrides and task.slave_id in mem_models:
                orig_s = mem_models[task.slave_id].spec
                new_s = mem_models[s_id].spec
                if orig_s.base_addr <= eff_base < orig_s.base_addr + orig_s.size_bytes:
                    offset = eff_base - orig_s.base_addr
                    if offset < new_s.size_bytes:
                        eff_base = new_s.base_addr + offset
            bursts = split_axi4_bursts(eff_base, task.total_bytes, arch.beat_bytes, arch.max_burst_beats)
            b_procs = [
                env.process(
                    _run_burst(
                        task.id,
                        m_id,
                        s_id,
                        task.op,
                        b.addr,
                        b.size_bytes,
                        b.n_beats,
                        master.priority,
                    )
                )
                for b in bursts
            ]
            yield simpy.AllOf(env, b_procs)
            comp_ps = round(task.compute_time_ns * 1000.0)
            if comp_ps > 0:
                yield env.timeout(comp_ps)
                stats[m_id].compute_ps += comp_ps
            done_events[task.id].succeed()

    by_master: dict[str, list[Any]] = {m.id: [] for m in arch.masters}
    for t in req.workload.tasks:
        eff_m = req.mapping.master_overrides.get(t.master_id, t.master_id)
        by_master[eff_m].append(t)
    for m_id, tlist in by_master.items():
        if tlist:
            env.process(_run_master_seq(m_id, tlist))

    env.run()

    total_ps = int(env.now)
    undone = [t.id for t in req.workload.tasks if not done_events[t.id].triggered]
    if undone:
        return SimulationResult(
            status="deadlock",
            error_message="unfinished tasks: " + ",".join(undone),
            tlm_mode="SIMPY_ALIGNED",
            total_sim_time_ps=total_ps,
            wall_time_ms=(time.perf_counter() - t0) * 1000.0,
        )
    total_bytes = sum(s.total_bytes for s in stats.values())
    total_tx = sum(len(s.latencies_ps) for s in stats.values())
    sys_tp = (total_bytes / (total_ps / 1e12)) / 1e9 if total_ps > 0 else 0.0

    m_metrics: dict[str, MasterMetrics] = {}
    for m in arch.masters:
        st = stats[m.id]
        lats_ns = sorted(x / 1000.0 for x in st.latencies_ps)
        xfer_tot = st.transfer_ps + st.memory_ps
        denom = max(1, st.compute_ps + xfer_tot + st.contention_ps)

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
            transfer_time_ps=xfer_tot,
            contention_time_ps=st.contention_ps,
            outstanding_stall_ps=0,
            bus_xfer_time_ps=st.transfer_ps,
            memory_time_ps=st.memory_ps,
            rho_compute=st.compute_ps / denom,
            rho_transfer=xfer_tot / denom,
            rho_contention=st.contention_ps / denom,
            rho_outstanding_stall=0.0,
        )

    return SimulationResult(
        status="ok",
        tlm_mode="SIMPY_ALIGNED",
        total_sim_time_ps=total_ps,
        wall_time_ms=(time.perf_counter() - t0) * 1000.0,
        total_transactions=total_tx,
        total_bytes=total_bytes,
        system_throughput_gbps=sys_tp,
        bus_utilization=min(1.0, sys_tp / max(arch.peak_bw_gbps, 1e-9)),
        dram_row_hits=sum(m.row_hits for m in mem_models.values()),
        dram_row_conflicts=sum(m.row_conflicts for m in mem_models.values()),
        masters=m_metrics,
        tx_records=tx_records,
    )
