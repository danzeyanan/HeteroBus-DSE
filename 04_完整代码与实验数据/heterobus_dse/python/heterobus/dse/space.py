"""Mixed discrete-continuous DSE search space, Fidelity-0 pruning, and SystemC evaluator."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from typing import Any

from heterobus.analytical.axi_formulas import analytical_feasibility_upper_bound
from heterobus.analytical.cost_proxy import CostWeights, compute_normalized_cost
from heterobus.engine_client.systemc_pool import PersistentSystemCPool
from heterobus.schemas.architecture import ArchitectureSpec
from heterobus.schemas.mapping import SimulationRequest
from heterobus.schemas.result import SimulationResult
from heterobus.schemas.workload import WorkloadSpec
from heterobus.workloads.nn_dag_compiler import NNLayerEntry, compile_nn_layers_to_dag

TOPOLOGIES: tuple[str, ...] = ("shared_bus", "hierarchical_bus", "crossbar")
ARBITERS: tuple[str, ...] = ("FP", "RR", "WRR", "DRR", "TDMA", "AXI4_QOS")
BUS_WIDTHS: tuple[int, ...] = (32, 64, 128, 256, 512)
BUS_FREQS: tuple[float, ...] = (400.0, 600.0, 800.0, 1000.0, 1200.0, 1500.0)
MAX_BURSTS: tuple[int, ...] = (4, 8, 16, 32)
FIFO_DEPTHS: tuple[int, ...] = (4, 8, 16)
CIM_MACROS: tuple[int, ...] = (2, 4, 8, 16)


@dataclass(frozen=True)
class DesignPoint:
    topology: str = "shared_bus"
    arbiter: str = "RR"
    bus_width_bits: int = 128
    bus_freq_mhz: float = 1000.0
    max_burst_beats: int = 16
    ingress_fifo_depth: int = 8
    cim_num_macros: int = 4
    split_rw_channels: bool = True

    def key(self) -> tuple[Any, ...]:
        return (
            self.topology,
            self.arbiter,
            self.bus_width_bits,
            self.bus_freq_mhz,
            self.max_burst_beats,
            self.ingress_fifo_depth,
            self.cim_num_macros,
            self.split_rw_channels,
        )

    def to_unit_vector(self) -> list[float]:
        return [
            TOPOLOGIES.index(self.topology) / float(len(TOPOLOGIES) - 1),
            ARBITERS.index(self.arbiter) / float(len(ARBITERS) - 1),
            BUS_WIDTHS.index(self.bus_width_bits) / float(len(BUS_WIDTHS) - 1),
            BUS_FREQS.index(self.bus_freq_mhz) / float(len(BUS_FREQS) - 1),
            MAX_BURSTS.index(self.max_burst_beats) / float(len(MAX_BURSTS) - 1),
            FIFO_DEPTHS.index(self.ingress_fifo_depth) / float(len(FIFO_DEPTHS) - 1),
            CIM_MACROS.index(self.cim_num_macros) / float(len(CIM_MACROS) - 1),
            1.0 if self.split_rw_channels else 0.0,
        ]

    def to_mixed_vector(self) -> list[float]:
        """One-hot categorical (topology + arbiter) + normalized ordinal coordinates (15 dims)."""
        topo_oh = [1.0 if t == self.topology else 0.0 for t in TOPOLOGIES]
        arb_oh = [1.0 if a == self.arbiter else 0.0 for a in ARBITERS]
        rest = [
            BUS_WIDTHS.index(self.bus_width_bits) / float(len(BUS_WIDTHS) - 1),
            BUS_FREQS.index(self.bus_freq_mhz) / float(len(BUS_FREQS) - 1),
            MAX_BURSTS.index(self.max_burst_beats) / float(len(MAX_BURSTS) - 1),
            FIFO_DEPTHS.index(self.ingress_fifo_depth) / float(len(FIFO_DEPTHS) - 1),
            CIM_MACROS.index(self.cim_num_macros) / float(len(CIM_MACROS) - 1),
            1.0 if self.split_rw_channels else 0.0,
        ]
        return topo_oh + arb_oh + rest

    @staticmethod
    def from_mixed_vector(vec: list[float]) -> DesignPoint:
        def _pick(seq: tuple[Any, ...], v: float) -> Any:
            clamped = max(0.0, min(1.0, float(v)))
            idx = round(clamped * (len(seq) - 1))
            return seq[idx]

        n_t = len(TOPOLOGIES)
        n_a = len(ARBITERS)
        topo_idx = max(range(n_t), key=lambda i: vec[i])
        arb_idx = max(range(n_a), key=lambda i: vec[n_t + i])
        off = n_t + n_a
        return DesignPoint(
            topology=TOPOLOGIES[topo_idx],
            arbiter=ARBITERS[arb_idx],
            bus_width_bits=int(_pick(BUS_WIDTHS, vec[off])),
            bus_freq_mhz=float(_pick(BUS_FREQS, vec[off + 1])),
            max_burst_beats=int(_pick(MAX_BURSTS, vec[off + 2])),
            ingress_fifo_depth=int(_pick(FIFO_DEPTHS, vec[off + 3])),
            cim_num_macros=int(_pick(CIM_MACROS, vec[off + 4])),
            split_rw_channels=bool(vec[off + 5] >= 0.5),
        )

    @staticmethod
    def from_unit_vector(vec: list[float]) -> DesignPoint:
        def _pick(seq: tuple[Any, ...], v: float) -> Any:
            clamped = max(0.0, min(1.0, float(v)))
            idx = round(clamped * (len(seq) - 1))
            return seq[idx]

        return DesignPoint(
            topology=str(_pick(TOPOLOGIES, vec[0])),
            arbiter=str(_pick(ARBITERS, vec[1])),
            bus_width_bits=int(_pick(BUS_WIDTHS, vec[2])),
            bus_freq_mhz=float(_pick(BUS_FREQS, vec[3])),
            max_burst_beats=int(_pick(MAX_BURSTS, vec[4])),
            ingress_fifo_depth=int(_pick(FIFO_DEPTHS, vec[5])),
            cim_num_macros=int(_pick(CIM_MACROS, vec[6])),
            split_rw_channels=bool(vec[7] >= 0.5),
        )


@dataclass(frozen=True)
class EvalRecord:
    eval_idx: int
    design: DesignPoint
    feasible: bool
    pruned_by_f0: bool
    throughput_gbps: float
    normalized_cost: float
    cpu_p99_ns: float
    bus_utilization: float
    cim_weight_reload_ratio: float
    jains_fairness: float
    result: SimulationResult | None = None

    def to_summary_dict(self) -> dict[str, Any]:
        d = asdict(self.design)
        d.update(
            {
                "eval_idx": self.eval_idx,
                "feasible": self.feasible,
                "pruned_by_f0": self.pruned_by_f0,
                "throughput_gbps": round(self.throughput_gbps, 4),
                "normalized_cost": round(self.normalized_cost, 4),
                "cpu_p99_ns": round(self.cpu_p99_ns, 3),
                "bus_utilization": round(self.bus_utilization, 4),
                "cim_weight_reload_ratio": round(self.cim_weight_reload_ratio, 4),
                "jains_fairness": round(self.jains_fairness, 4),
            }
        )
        return d


def apply_design_point(base_arch: ArchitectureSpec, dp: DesignPoint) -> ArchitectureSpec:
    arch = base_arch.model_copy(deep=True)
    arch.topology = dp.topology  # type: ignore[assignment]
    arch.arbiter = dp.arbiter  # type: ignore[assignment]
    arch.bus_width_bits = dp.bus_width_bits  # type: ignore[assignment]
    arch.bus_freq_mhz = dp.bus_freq_mhz
    arch.max_burst_beats = dp.max_burst_beats
    arch.ingress_fifo_depth = dp.ingress_fifo_depth
    arch.split_rw_channels = dp.split_rw_channels
    for m in arch.masters:
        if m.kind == "CIM" and m.cim_macro is not None:
            m.cim_macro.num_macros = dp.cim_num_macros
    return arch


class DseEvaluator:
    """Per-run isolated Fidelity-0 + SystemC AT Fidelity-1 evaluator with real measured sim_wall_s."""

    def __init__(
        self,
        base_arch: ArchitectureSpec,
        pool: PersistentSystemCPool,
        nn_layers: tuple[str, list[NNLayerEntry]] | None = None,
        fixed_workload: WorkloadSpec | None = None,
        cost_weights: CostWeights | None = None,
        min_throughput_floor_gbps: float = 0.0,
        deadline_ns: float | None = None,
        shared_cache: dict[tuple[Any, ...], EvalRecord] | None = None,
        max_layers: int | None = None,
    ) -> None:
        self.base_arch = base_arch
        self.pool = pool
        self.nn_layers = nn_layers
        self.fixed_workload = fixed_workload
        self.cost_weights = cost_weights
        self.min_throughput_floor_gbps = min_throughput_floor_gbps
        self.deadline_ns = deadline_ns
        # Default: independent empty cache per evaluator instance (fixes E9)
        self._cache: dict[tuple[Any, ...], EvalRecord] = shared_cache if shared_cache is not None else {}
        self.max_layers = max_layers
        self.eval_count = 0
        self.cache_hits = 0
        self.sim_wall_s = 0.0

    def evaluate(self, dp: DesignPoint) -> EvalRecord:
        k = dp.key()
        if k in self._cache:
            cached = self._cache[k]
            self.eval_count += 1
            self.cache_hits += 1
            return EvalRecord(
                eval_idx=self.eval_count,
                design=cached.design,
                feasible=cached.feasible,
                pruned_by_f0=cached.pruned_by_f0,
                throughput_gbps=cached.throughput_gbps,
                normalized_cost=cached.normalized_cost,
                cpu_p99_ns=cached.cpu_p99_ns,
                bus_utilization=cached.bus_utilization,
                cim_weight_reload_ratio=cached.cim_weight_reload_ratio,
                jains_fairness=cached.jains_fairness,
                result=cached.result,
            )

        self.eval_count += 1
        arch = apply_design_point(self.base_arch, dp)
        cost, _ = compute_normalized_cost(arch, self.cost_weights)

        if self.nn_layers is not None:
            wl, _ = compile_nn_layers_to_dag(self.nn_layers[0], self.nn_layers[1], arch, max_layers=self.max_layers)
        elif self.fixed_workload is not None:
            wl = self.fixed_workload
        else:
            raise ValueError("DseEvaluator requires either nn_layers or fixed_workload.")

        total_bytes = sum(t.total_bytes for t in wl.tasks)
        eff_floor = self.min_throughput_floor_gbps
        if self.deadline_ns is not None and self.deadline_ns > 0:
            eff_floor = max(eff_floor, float(total_bytes) / self.deadline_ns)

        ok_f0, _ = analytical_feasibility_upper_bound(
            arch, total_bytes, min_throughput_gbps=eff_floor
        )
        if not ok_f0:
            rec = EvalRecord(
                eval_idx=self.eval_count,
                design=dp,
                feasible=False,
                pruned_by_f0=True,
                throughput_gbps=0.0,
                normalized_cost=cost,
                cpu_p99_ns=1e5,
                bus_utilization=0.0,
                cim_weight_reload_ratio=0.0,
                jains_fairness=0.0,
                result=None,
            )
            self._cache[k] = rec
            return rec

        t0 = time.perf_counter()
        res = self.pool.run(SimulationRequest(architecture=arch, workload=wl))
        self.sim_wall_s += time.perf_counter() - t0

        cpu_m = next((m for m in res.masters.values() if m.kind == "CPU"), None)
        # Never substitute another master's p99 when CPU has 0 transactions (fixes E8)
        cpu_p99 = cpu_m.p99_latency_ns if (cpu_m and cpu_m.transactions > 0) else 0.0
        rec = EvalRecord(
            eval_idx=self.eval_count,
            design=dp,
            feasible=(res.status == "ok"),
            pruned_by_f0=False,
            throughput_gbps=res.system_throughput_gbps,
            normalized_cost=cost,
            cpu_p99_ns=cpu_p99,
            bus_utilization=res.bus_utilization,
            cim_weight_reload_ratio=res.cim_weight_reload_ratio,
            jains_fairness=res.jains_fairness_index,
            result=res,
        )
        self._cache[k] = rec
        return rec

    def evaluate_batch(self, dps: list[DesignPoint]) -> list[EvalRecord]:
        """Evaluate a batch of DesignPoints concurrently across pool workers with deterministic order."""
        if len(dps) <= 1 or self.pool.num_workers <= 1:
            return [self.evaluate(dp) for dp in dps]

        pending: list[tuple[DesignPoint, ArchitectureSpec, float, WorkloadSpec]] = []
        seen_batch: set[tuple[Any, ...]] = set()
        for dp in dps:
            k = dp.key()
            if k in self._cache or k in seen_batch:
                continue
            seen_batch.add(k)
            arch = apply_design_point(self.base_arch, dp)
            cost, _ = compute_normalized_cost(arch, self.cost_weights)
            if self.nn_layers is not None:
                wl, _ = compile_nn_layers_to_dag(
                    self.nn_layers[0], self.nn_layers[1], arch, max_layers=self.max_layers
                )
            elif self.fixed_workload is not None:
                wl = self.fixed_workload
            else:
                raise ValueError("DseEvaluator requires either nn_layers or fixed_workload.")
            total_bytes = sum(t.total_bytes for t in wl.tasks)
            eff_floor = self.min_throughput_floor_gbps
            if self.deadline_ns is not None and self.deadline_ns > 0:
                eff_floor = max(eff_floor, float(total_bytes) / self.deadline_ns)
            ok_f0, _ = analytical_feasibility_upper_bound(arch, total_bytes, min_throughput_gbps=eff_floor)
            if not ok_f0:
                self._cache[k] = EvalRecord(
                    eval_idx=0,
                    design=dp,
                    feasible=False,
                    pruned_by_f0=True,
                    throughput_gbps=0.0,
                    normalized_cost=cost,
                    cpu_p99_ns=1e5,
                    bus_utilization=0.0,
                    cim_weight_reload_ratio=0.0,
                    jains_fairness=0.0,
                    result=None,
                )
            else:
                pending.append((dp, arch, cost, wl))

        if pending:
            def _run_one(item: tuple[DesignPoint, ArchitectureSpec, float, WorkloadSpec]) -> tuple[DesignPoint, float, SimulationResult, float]:
                dp_i, arch_i, cost_i, wl_i = item
                t0 = time.perf_counter()
                res_i = self.pool.run(SimulationRequest(architecture=arch_i, workload=wl_i))
                return dp_i, cost_i, res_i, time.perf_counter() - t0

            with ThreadPoolExecutor(max_workers=min(self.pool.num_workers, len(pending))) as ex:
                for dp_i, cost_i, res_i, dt_i in ex.map(_run_one, pending):
                    self.sim_wall_s += dt_i
                    cpu_m = next((m for m in res_i.masters.values() if m.kind == "CPU"), None)
                    cpu_p99 = cpu_m.p99_latency_ns if (cpu_m and cpu_m.transactions > 0) else 0.0
                    self._cache[dp_i.key()] = EvalRecord(
                        eval_idx=0,
                        design=dp_i,
                        feasible=(res_i.status == "ok"),
                        pruned_by_f0=False,
                        throughput_gbps=res_i.system_throughput_gbps,
                        normalized_cost=cost_i,
                        cpu_p99_ns=cpu_p99,
                        bus_utilization=res_i.bus_utilization,
                        cim_weight_reload_ratio=res_i.cim_weight_reload_ratio,
                        jains_fairness=res_i.jains_fairness_index,
                        result=res_i,
                    )

        # Replay in original order so eval_count and cache_hits match sequential accounting
        out: list[EvalRecord] = []
        for dp in dps:
            cached = self._cache[dp.key()]
            self.eval_count += 1
            out.append(
                EvalRecord(
                    eval_idx=self.eval_count,
                    design=cached.design,
                    feasible=cached.feasible,
                    pruned_by_f0=cached.pruned_by_f0,
                    throughput_gbps=cached.throughput_gbps,
                    normalized_cost=cached.normalized_cost,
                    cpu_p99_ns=cached.cpu_p99_ns,
                    bus_utilization=cached.bus_utilization,
                    cim_weight_reload_ratio=cached.cim_weight_reload_ratio,
                    jains_fairness=cached.jains_fairness,
                    result=cached.result,
                )
            )
        return out

