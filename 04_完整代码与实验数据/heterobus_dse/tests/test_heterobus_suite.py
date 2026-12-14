"""Full-stack Pytest + Hypothesis verification suite for HeteroBus-DSE v2."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from heterobus.ai.hybrid_warmstart_dse import run_trace_guided_hybrid_dse
from heterobus.ai.nl2template import NL2TemplateCompiler
from heterobus.analysis.bottleneck_analyzer import diagnose_bottlenecks
from heterobus.analysis.crossover_detector import sweep_crossover_phase_diagram
from heterobus.analysis.parity import verify_zero_contention_parity
from heterobus.analytical.axi_formulas import (
    littles_law_min_outstanding,
    split_axi4_bursts,
    zero_contention_burst_latency_ps,
)
from heterobus.analytical.cost_proxy import compute_normalized_cost
from heterobus.dse.explorers import (
    run_botorch_qnehvi_explorer,
    run_motpe_explorer,
    run_nsga2_explorer,
    run_sobol_explorer,
)
from heterobus.dse.pareto_metrics import compute_hypervolume, pareto_front, select_knee_point_topsis
from heterobus.dse.space import DseEvaluator
from heterobus.engine_client.systemc_pool import PersistentSystemCPool
from heterobus.schemas import (
    ArchitectureSpec,
    CimMacroConfig,
    MasterConfig,
    SimulationRequest,
    SlaveConfig,
    TaskNode,
    WorkloadSpec,
)
from heterobus.workloads.nn_dag_compiler import compile_nn_layers_to_dag, load_nn_layers
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

ROOT = Path(__file__).resolve().parents[1]


def _load_tpl(rel: str) -> tuple[ArchitectureSpec, WorkloadSpec]:
    raw = yaml.safe_load((ROOT / rel).read_text(encoding="utf-8"))
    arch = ArchitectureSpec.model_validate(raw["architecture"])
    if "nn_layers_file" in raw:
        name, layers = load_nn_layers(ROOT / raw["nn_layers_file"])
        wl, _ = compile_nn_layers_to_dag(name, layers, arch)
    else:
        wl = WorkloadSpec.model_validate(raw["workload"])
    return arch, wl


def test_schema_invariant_guards() -> None:
    # Overlapping slave address ranges must be rejected
    with pytest.raises(ValidationError):
        ArchitectureSpec(
            masters=[MasterConfig(id="CPU", kind="CPU")],
            slaves=[
                SlaveConfig(id="S0", base_addr=0, size_bytes=8192),
                SlaveConfig(id="S1", base_addr=4096, size_bytes=8192),
            ],
        )

    # DAG cycle must be rejected
    with pytest.raises(ValidationError):
        WorkloadSpec(
            name="cyclic",
            tasks=[
                TaskNode(id="a", master_id="CPU", slave_id="SRAM", deps=["b"]),
                TaskNode(id="b", master_id="CPU", slave_id="SRAM", deps=["a"]),
            ],
        )


def test_nn_compiler_cim_weight_tiling() -> None:
    name, layers = load_nn_layers(ROOT / "configs/nn_layers/tinyllama_decode.yaml")
    arch_small = ArchitectureSpec(
        masters=[
            MasterConfig(id="CPU", kind="CPU"),
            MasterConfig(id="VPU", kind="VPU"),
            MasterConfig(id="CIM", kind="CIM", cim_macro=CimMacroConfig(num_macros=2)),
        ],
        slaves=[
            SlaveConfig(id="SRAM", kind="SimpleSRAM", base_addr=0, size_bytes=33554432),
            SlaveConfig(id="DRAM", kind="BankedDRAM", base_addr=33554432, size_bytes=134217728),
        ],
    )
    arch_large = arch_small.model_copy(deep=True)
    assert arch_large.masters[2].cim_macro is not None
    arch_large.masters[2].cim_macro.num_macros = 16

    _, meta_small = compile_nn_layers_to_dag(name, layers, arch_small)
    _, meta_large = compile_nn_layers_to_dag(name, layers, arch_large)
    assert meta_small["total_tiles"] > meta_large["total_tiles"]
    assert meta_small["cim_capacity_bytes"] < meta_large["cim_capacity_bytes"]


@settings(max_examples=80)
@given(
    base_addr=st.integers(min_value=0, max_value=1_000_000),
    total_bytes=st.integers(min_value=1, max_value=32768),
    beat_bytes=st.sampled_from([4, 8, 16, 32, 64]),
    max_burst=st.sampled_from([1, 4, 8, 16, 32, 64, 256]),
)
def test_axi4_4kb_split_properties(
    base_addr: int,
    total_bytes: int,
    beat_bytes: int,
    max_burst: int,
) -> None:
    bursts = split_axi4_bursts(base_addr, total_bytes, beat_bytes, max_burst)
    assert sum(b.size_bytes for b in bursts) == total_bytes
    for b in bursts:
        assert (b.addr % 4096) + b.size_bytes <= 4096
        assert 1 <= b.n_beats <= max_burst


def test_axi4_rw_asymmetry_and_littles_law() -> None:
    t_rd = zero_contention_burst_latency_ps("READ", n_beats=16, t_clk_ps=1000, target_latency_ps=10000)
    t_wr = zero_contention_burst_latency_ps("WRITE", n_beats=16, t_clk_ps=1000, target_latency_ps=10000)
    assert t_rd == 28000
    assert t_wr == 29000  # Includes extra B-response cycle
    assert littles_law_min_outstanding(16.0, 40000, 256) == 3


def test_tri_party_zero_ps_parity() -> None:
    arch, wl = _load_tpl("configs/templates/01_minimal_sanity/template.yaml")
    with PersistentSystemCPool(num_workers=1) as pool:
        rep = verify_zero_contention_parity(SimulationRequest(architecture=arch, workload=wl), pool)
    assert rep.passed, f"Expected 0-ps parity, got {rep}"


def test_all_topologies_arbiters_and_lt_vs_at() -> None:
    arch, wl = _load_tpl("configs/templates/04_realtime_mixed_criticality/template.yaml")
    with PersistentSystemCPool(num_workers=2) as pool:
        res_at = pool.run(SimulationRequest(architecture=arch, workload=wl))
        arch_lt = arch.model_copy(deep=True)
        arch_lt.tlm_mode = "TLM_LT"
        res_lt = pool.run(SimulationRequest(architecture=arch_lt, workload=wl))
        assert res_at.status == "ok" and res_lt.status == "ok"
        assert res_lt.masters["CIM"].contention_time_ps == 0
        assert res_at.masters["CIM"].contention_time_ps > 0
        assert res_at.masters["CPU"].p99_latency_ns > res_lt.masters["CPU"].p99_latency_ns

        # Verify hierarchical bridge packing & byte conservation
        arch_h = arch.model_copy(deep=True)
        arch_h.topology = "hierarchical_bus"
        res_h = pool.run(SimulationRequest(architecture=arch_h, workload=wl))
        assert res_h.total_bytes == res_at.total_bytes
        assert res_h.bridge_pack_cycles > 0

        # Verify all 6 arbiters execute cleanly
        for arb in ("FP", "RR", "WRR", "DRR", "TDMA", "AXI4_QOS"):
            a = arch.model_copy(deep=True)
            a.arbiter = arb  # type: ignore[assignment]
            r = pool.run(SimulationRequest(architecture=a, workload=wl))
            assert r.status == "ok" and r.total_transactions > 0


def test_crossover_phase_and_quadrant_orthogonality() -> None:
    arch, wl = _load_tpl("configs/templates/04_realtime_mixed_criticality/template.yaml")
    with PersistentSystemCPool(num_workers=2) as pool:
        cells = sweep_crossover_phase_diagram(arch, wl, pool, widths=[32, 128, 512], compute_scales=[0.25, 4.0])
        assert len(cells) == 6
        for c in cells:
            total_rho = c.rho_compute + c.rho_transfer + c.rho_contention + c.rho_outstanding_stall
            assert abs(total_rho - 1.0) < 1e-6

        # Verify max_outstanding=1 triggers measurable outstanding stall
        a1 = arch.model_copy(deep=True)
        for m in a1.masters:
            m.max_outstanding = 1
        r1 = pool.run(SimulationRequest(architecture=a1, workload=wl))
        diag = diagnose_bottlenecks(a1, r1)
        assert diag.quadrants["rho_outstanding_stall"] > 0.0


def test_dse_explorers_and_nl2template_guardrails() -> None:
    arch, wl = _load_tpl("configs/templates/04_realtime_mixed_criticality/template.yaml")
    cost, breakdown = compute_normalized_cost(arch)
    assert cost > 0 and abs(breakdown["total"] - cost) < 1e-6

    with PersistentSystemCPool(num_workers=2) as pool:
        ev = DseEvaluator(base_arch=arch, pool=pool, fixed_workload=wl)
        r_sobol = run_sobol_explorer(ev, budget=8, seed=7)
        r_nsga = run_nsga2_explorer(ev, budget=10, seed=7)
        r_motpe = run_motpe_explorer(ev, budget=8, seed=7)
        r_bo = run_botorch_qnehvi_explorer(ev, budget=10, seed=7, n_init=6)
        r_hyb = run_trace_guided_hybrid_dse(ev, budget=12, seed=7, warmstart_rounds=6)

        for recs in (r_sobol, r_nsga, r_motpe, r_bo, r_hyb):
            assert len(recs) >= 8
            assert compute_hypervolume(recs) > 0.0
        pf = pareto_front(r_hyb)
        assert select_knee_point_topsis(pf) is not None

        nl = NL2TemplateCompiler().compile(
            "Design a 256-bit 1000MHz hierarchical bus with DRR for Edge-Vision ResNet",
            pool=pool,
        )
        assert nl.smoke_sim_ok
        assert nl.request.architecture.topology == "hierarchical_bus"
        assert nl.request.architecture.arbiter == "DRR"


def test_cim_weight_tiling_cliff_monotonic() -> None:
    """Fix 1 verification: sweeping cim_num_macros 1..32 on Edge-LLM Decode produces a real cliff."""
    name, layers = load_nn_layers(ROOT / "configs/nn_layers/tinyllama_decode.yaml")
    raw = yaml.safe_load((ROOT / "configs/templates/03_edge_llm_decode/template.yaml").read_text(encoding="utf-8"))
    base_arch = ArchitectureSpec.model_validate(raw["architecture"])

    ratios: list[float] = []
    reload_bytes: list[float] = []
    for n_macros in (1, 2, 4, 8, 16, 32):
        a = base_arch.model_copy(deep=True)
        for m in a.masters:
            if m.kind == "CIM" and m.cim_macro is not None:
                m.cim_macro.num_macros = n_macros
        _, meta = compile_nn_layers_to_dag(name, layers, a)
        ratios.append(meta["weight_reload_ratio"])
        reload_bytes.append(meta["total_weight_reload_bytes"])

    # Weight reload bytes & ratio MUST drop significantly as layers fit on-chip (64KB -> 2048KB)
    assert reload_bytes[0] > reload_bytes[-1] * 4.0
    assert ratios[0] - ratios[-1] > 0.20
    # Monotonically non-increasing across capacity expansion
    for i in range(len(ratios) - 1):
        assert ratios[i] >= ratios[i + 1] - 1e-9


def test_nl2template_llm_self_repair_and_replay(tmp_path: Path) -> None:
    """Fix 4 verification: LLMClient replay & Pydantic ValidationError self-repair loop."""
    from heterobus.ai.llm_client import LLMClient
    from heterobus.ai.nl2template import _deterministic_nl_parse

    valid_req = _deterministic_nl_parse("256-bit 1000MHz crossbar with AXI4_QOS for Edge-LLM decode")
    broken_req = _deterministic_nl_parse("256-bit 1000MHz crossbar with AXI4_QOS for Edge-LLM decode")
    # Deliberately corrupt slave addresses to overlap -> triggers Pydantic ValidationError
    broken_req["architecture"]["slaves"][1]["base_addr"] = 1024

    class _MockRepairLLM(LLMClient):
        def __init__(self) -> None:
            super().__init__(offline_mode=False, base_url="http://mock", api_key="mock")
            self.calls = 0

        def chat_json(
            self,
            system_prompt: str,
            user_prompt: str,
            timeout_s: float = 30.0,
            replay_key: str | None = None,
        ) -> dict[str, object]:
            self.calls += 1
            if self.calls == 1:
                return broken_req
            # On attempt 2, verify Pydantic ValidationError stack was genuinely fed back
            assert "ValidationError" in user_prompt or "overlap" in user_prompt.lower()
            return valid_req

    mock_llm = _MockRepairLLM()
    with PersistentSystemCPool(num_workers=1) as pool:
        res = NL2TemplateCompiler(llm_client=mock_llm).compile(
            "256-bit 1000MHz crossbar with AXI4_QOS for Edge-LLM decode",
            pool=pool,
        )
    assert mock_llm.calls == 2
    assert res.repair_rounds == 1
    assert res.smoke_sim_ok
