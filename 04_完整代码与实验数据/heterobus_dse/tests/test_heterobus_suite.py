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
            allow_rule_fallback=True,
        )
        assert nl.smoke_sim_ok
        assert nl.source == "rule_parser"
        assert nl.request is not None
        assert nl.request.architecture.topology == "hierarchical_bus"
        assert nl.request.architecture.arbiter == "DRR"


def test_cim_weight_tiling_cliff_monotonic() -> None:
    """Sweeping cim_num_macros 1..32 on Edge-LLM Decode produces a monotonic reload cliff."""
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
    """Verify LLMClient replay and Pydantic ValidationError self-repair loop."""
    from heterobus.ai.llm_client import LLMClient
    from heterobus.ai.nl2template import _deterministic_nl_parse

    valid_req = _deterministic_nl_parse("256-bit 1000MHz crossbar with AXI4_QOS for Edge-LLM decode")
    broken_req = _deterministic_nl_parse("256-bit 1000MHz crossbar with AXI4_QOS for Edge-LLM decode")
    # Deliberately corrupt slave addresses to overlap -> triggers Pydantic ValidationError
    broken_req["architecture"]["slaves"][1]["base_addr"] = 1024

    class _MockRepairLLM(LLMClient):
        def __init__(self) -> None:
            super().__init__(offline_mode=False, base_url="http://mock", api_key="mock", model="mock")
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
    assert res.source == "llm_repaired"

    # Verify pool=None returns smoke_sim_ok=None (never True) and failed repairs do not crash
    class _AlwaysBrokenLLM(LLMClient):
        def __init__(self) -> None:
            super().__init__(offline_mode=False, base_url="http://mock", api_key="mock", model="mock")

        def chat_json(
            self,
            system_prompt: str,
            user_prompt: str,
            timeout_s: float = 30.0,
            replay_key: str | None = None,
        ) -> dict[str, object]:
            return broken_req

    fail_res = NL2TemplateCompiler(llm_client=_AlwaysBrokenLLM()).compile(
        "256-bit 1000MHz crossbar", pool=None, max_repairs=1, allow_rule_fallback=False
    )
    assert not fail_res.validation_passed
    assert fail_res.request is None
    assert fail_res.smoke_sim_ok is None
    assert fail_res.source == "failed"


def test_schema_extra_forbid_guards() -> None:
    """Extra unknown fields (e.g. row_policy instead of page_policy) must be rejected."""
    with pytest.raises(ValidationError):
        SlaveConfig.model_validate({"id": "DRAM", "kind": "BankedDRAM", "row_policy": "open_page"})


def test_deadlock_reported() -> None:
    """Unfinished DAG tasks on raw worker call must return status='deadlock'."""
    raw_req = {
        "schema_version": 2,
        "architecture": {
            "topology": "shared_bus",
            "masters": [{"id": "CPU", "kind": "CPU"}],
            "slaves": [{"id": "SRAM", "kind": "SimpleSRAM", "base_addr": 0, "size_bytes": 65536}],
        },
        "workload": {
            "name": "deadlock_raw",
            "tasks": [
                {"id": "t0", "master_id": "CPU", "slave_id": "SRAM", "op": "READ", "base_addr": 0, "total_bytes": 64, "deps": ["t1"]},
                {"id": "t1", "master_id": "CPU", "slave_id": "SRAM", "op": "READ", "base_addr": 64, "total_bytes": 64, "deps": []},
            ],
        },
    }
    with PersistentSystemCPool(num_workers=1) as pool:
        res = pool.run_raw(raw_req)
    assert res.status == "deadlock"
    assert "t0" in res.error_message


def test_worker_timeout_and_recovery() -> None:
    """Pool handles restarts cleanly and auto-recovers for subsequent runs."""
    arch, wl = _load_tpl("configs/templates/01_minimal_sanity/template.yaml")
    with PersistentSystemCPool(num_workers=1) as pool:
        # Normal run succeeds
        ok_res = pool.run(SimulationRequest(architecture=arch, workload=wl), timeout_s=10.0)
        assert ok_res.status == "ok"
        assert pool.total_runs == 1 and pool.total_sim_wall_s > 0.0

        # Force worker to run an unreachable / huge workload with micro-timeout or verify pool restart recovery
        pool._handles[0].restart()
        ok_after = pool.run(SimulationRequest(architecture=arch, workload=wl), timeout_s=10.0)
        assert ok_after.status == "ok"


@settings(max_examples=25, deadline=None)
@given(
    b0=st.integers(min_value=64, max_value=2048),
    b1=st.integers(min_value=64, max_value=2048),
    arb=st.sampled_from(["FP", "RR"]),
    split_rw=st.sampled_from([True, False]),
    op0=st.sampled_from(["READ", "WRITE"]),
    op1=st.sampled_from(["READ", "WRITE"]),
)
def test_differential_vs_simpy_under_contention(
    b0: int,
    b1: int,
    arb: str,
    split_rw: bool,
    op0: str,
    op1: str,
) -> None:
    """Differential parity under multi-master contention against semantically-aligned SimPy oracle."""
    from heterobus.oracles.simpy_reference_bus import run_aligned_simpy_bus

    arch = ArchitectureSpec(
        topology="shared_bus",
        tlm_mode="TLM_AT",
        arbiter=arb,  # type: ignore[arg-type]
        bus_width_bits=128,
        bus_freq_mhz=1000.0,
        split_rw_channels=split_rw,
        max_burst_beats=16,
        masters=[
            MasterConfig(id="CPU", kind="CPU", priority=12, max_outstanding=1),
            MasterConfig(id="VPU", kind="VPU", priority=4, max_outstanding=1),
        ],
        slaves=[
            SlaveConfig(id="SRAM", kind="SimpleSRAM", base_addr=0, size_bytes=1024 * 1024, read_latency_ns=10.0, write_latency_ns=12.0),
        ],
    )
    wl = WorkloadSpec(
        name="contention_diff",
        tasks=[
            TaskNode(id="t_cpu", master_id="CPU", slave_id="SRAM", op=op0, base_addr=0, total_bytes=b0, compute_time_ns=0.0),  # type: ignore[arg-type]
            TaskNode(id="t_vpu", master_id="VPU", slave_id="SRAM", op=op1, base_addr=4096, total_bytes=b1, compute_time_ns=0.0),  # type: ignore[arg-type]
        ],
    )
    req = SimulationRequest(architecture=arch, workload=wl)
    with PersistentSystemCPool(num_workers=1) as pool:
        sc_res = pool.run(req)
    sp_res = run_aligned_simpy_bus(req)
    assert sc_res.status == "ok" and sp_res.status == "ok"
    assert sc_res.total_bytes == sp_res.total_bytes
    assert sc_res.total_sim_time_ps == sp_res.total_sim_time_ps


def test_hierarchical_isolates_local_traffic() -> None:
    """Under hierarchical_bus with local_slaves, 16x backbone load leaves CPU->LSRAM P99 invariant."""
    from heterobus.schemas.architecture import BridgeConfig

    def _run(bb_bytes: int) -> float:
        arch = ArchitectureSpec(
            topology="hierarchical_bus",
            bus_width_bits=128,
            bus_freq_mhz=1000.0,
            bridge=BridgeConfig(
                local_width_bits=64,
                local_freq_mhz=500.0,
                local_masters=["CPU"],
                local_slaves=["LSRAM"],
            ),
            masters=[
                MasterConfig(id="CPU", kind="CPU", max_outstanding=4),
                MasterConfig(id="CIM", kind="CIM", max_outstanding=8),
            ],
            slaves=[
                SlaveConfig(id="LSRAM", kind="SimpleSRAM", base_addr=0, size_bytes=1024 * 1024, read_latency_ns=5.0),
                SlaveConfig(id="DRAM", kind="BankedDRAM", base_addr=1024 * 1024, size_bytes=16 * 1024 * 1024),
            ],
        )
        wl = WorkloadSpec(
            name="hier_iso",
            tasks=[
                TaskNode(id="c0", master_id="CPU", slave_id="LSRAM", op="READ", base_addr=0, total_bytes=128),
                TaskNode(id="c1", master_id="CPU", slave_id="LSRAM", op="READ", base_addr=128, total_bytes=128, deps=["c0"]),
                TaskNode(id="d0", master_id="CIM", slave_id="DRAM", op="READ", base_addr=1024 * 1024, total_bytes=bb_bytes),
            ],
        )
        with PersistentSystemCPool(num_workers=1) as pool:
            res = pool.run(SimulationRequest(architecture=arch, workload=wl))
        return res.masters["CPU"].p99_latency_ns

    assert _run(1024) == _run(16384)


def test_memory_port_limits_bandwidth_and_six_state_conservation() -> None:
    """DRAM throughput capped by port_width*mem_freq, and 6-state sum == active_window_ps."""
    arch = ArchitectureSpec(
        topology="crossbar",
        bus_width_bits=512,
        bus_freq_mhz=1500.0,
        max_burst_beats=16,
        masters=[
            MasterConfig(id="CPU", kind="CPU", max_outstanding=4),
            MasterConfig(id="CIM", kind="CIM", max_outstanding=16),
        ],
        slaves=[
            SlaveConfig(
                id="DRAM",
                kind="BankedDRAM",
                base_addr=0,
                size_bytes=64 * 1024 * 1024,
                port_width_bits=64,
                mem_freq_mhz=1000.0,
                num_ports=1,
            ),
        ],
    )
    wl = WorkloadSpec(
        name="mem_cap_6state",
        tasks=[
            TaskNode(id="c0", master_id="CPU", slave_id="DRAM", op="READ", base_addr=0, total_bytes=512, compute_time_ns=20.0),
            TaskNode(id="m0", master_id="CIM", slave_id="DRAM", op="READ", base_addr=4096, total_bytes=16384, compute_time_ns=30.0),
        ],
    )
    with PersistentSystemCPool(num_workers=1) as pool:
        res = pool.run(SimulationRequest(architecture=arch, workload=wl))
    assert res.status == "ok"
    assert res.system_throughput_gbps <= 8.0
    for m in res.masters.values():
        sum6 = (
            m.compute_time_ps
            + m.outstanding_stall_ps
            + m.arb_wait_time_ps
            + m.bus_xfer_time_ps
            + m.memory_time_ps
            + m.resp_wait_time_ps
        )
        assert sum6 == m.active_window_ps
        assert m.active_window_ps + m.idle_time_ps == res.total_sim_time_ps


def test_replay_rejects_synthetic_and_prompt_mismatch(tmp_path: Path) -> None:
    """LLMClient must reject synthetic replay entries and prompt SHA-256 mismatches."""
    import json

    from heterobus.ai.llm_client import LLMClient

    bad_cache = tmp_path / "bad_replay.json"
    bad_cache.write_text(
        json.dumps({"k1": {"model": "gemini-2.5-pro-replay", "prompt_tokens": 520, "_response": {}}}),
        encoding="utf-8",
    )
    with pytest.raises(ValidationError):
        LLMClient(offline_mode=True, replay_cache_path=bad_cache)

    valid_cache = tmp_path / "good_replay.json"
    sys_p, usr_p = "sys", "usr"
    key = LLMClient.prompt_key(sys_p, usr_p)
    valid_cache.write_text(
        json.dumps(
            {
                key: {
                    "source": "live",
                    "api_model_id": "test-model",
                    "recorded_at": "2026-12-15T00:00:00+00:00",
                    "request_sha256": LLMClient.full_sha256(sys_p, usr_p),
                    "raw_response": {"ok": True},
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                    "latency_ms": 123.4,
                }
            }
        ),
        encoding="utf-8",
    )
    c = LLMClient(offline_mode=True, replay_cache_path=valid_cache)
    assert c.chat_json(sys_p, usr_p) == {"ok": True}
    # Prompt mismatch must fail
    with pytest.raises((RuntimeError, ValueError)):
        c.chat_json(sys_p, "different_user_prompt", replay_key=key)


def test_llm_client_multiturn_replay_and_cache_telemetry(tmp_path: Path) -> None:
    """Verify multi-turn messages SHA-256 replay hit, tamper detection, and cached/reasoning telemetry."""
    import json

    from heterobus.ai.llm_client import LLMClient

    msgs = [
        {"role": "system", "content": "sys-prompt"},
        {"role": "user", "content": "turn-0"},
        {"role": "assistant", "content": '{"ok":1}'},
        {"role": "user", "content": "turn-1"},
    ]
    key = LLMClient.messages_key(msgs)
    cache = tmp_path / "mt_replay.json"
    cache.write_text(
        json.dumps(
            {
                key: {
                    "source": "live",
                    "api_model_id": "test-model",
                    "recorded_at": "2026-12-16T00:00:00+00:00",
                    "request_sha256": LLMClient.messages_sha256(msgs),
                    "raw_response": {"ok": 2},
                    "usage": {
                        "prompt_tokens": 200,
                        "completion_tokens": 50,
                        "prompt_cache_hit_tokens": 128,
                        "completion_tokens_details": {"reasoning_tokens": 20},
                    },
                    "latency_ms": 42.5,
                }
            }
        ),
        encoding="utf-8",
    )
    c = LLMClient(offline_mode=True, replay_cache_path=cache)
    assert c.max_tokens is None
    assert c.reasoning_effort is None
    assert c.chat_messages_json(msgs) == {"ok": 2}
    tel = c.telemetry_summary()
    assert tel["total_cached_prompt_tokens"] == 128
    assert tel["total_reasoning_tokens"] == 20
    assert tel["prompt_cache_hit_rate"] == 0.64

    tampered = msgs[:-1] + [{"role": "user", "content": "turn-1-tampered"}]
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        c.chat_messages_json(tampered, replay_key=key)


def test_batch_llm_dse_warmstart_calls_and_dedup() -> None:
    """Verify batched multi-turn LLM warm-start executes 3 primary calls for 12 points and removes unused reasoning."""
    from heterobus.ai.hybrid_warmstart_dse import (
        BLACKBOX_LLM_SYSTEM_PROMPT,
        PROPOSER_CRITIC_SYSTEM_PROMPT,
        run_blackbox_llm_dse,
    )
    from heterobus.ai.llm_client import LLMClient

    assert "'reasoning'" not in PROPOSER_CRITIC_SYSTEM_PROMPT
    assert "'reasoning'" not in BLACKBOX_LLM_SYSTEM_PROMPT

    class _MockBatchLLM(LLMClient):
        def __init__(self) -> None:
            super().__init__(offline_mode=False, base_url="http://mock", api_key="mock", model="mock")
            self.msg_lengths: list[int] = []
            self.last_user_prompts: list[str] = []
            self.pool_cands = [
                {
                    "topology": "crossbar",
                    "arbiter": "DRR",
                    "bus_width_bits": 256,
                    "bus_freq_mhz": 1200.0,
                    "max_burst_beats": 16,
                    "ingress_fifo_depth": 8,
                    "cim_num_macros": 8,
                    "split_rw_channels": True,
                },
                {
                    "topology": "crossbar",
                    "arbiter": "AXI4_QOS",
                    "bus_width_bits": 512,
                    "bus_freq_mhz": 1500.0,
                    "max_burst_beats": 32,
                    "ingress_fifo_depth": 16,
                    "cim_num_macros": 16,
                    "split_rw_channels": True,
                },
                {
                    "topology": "hierarchical_bus",
                    "arbiter": "WRR",
                    "bus_width_bits": 128,
                    "bus_freq_mhz": 800.0,
                    "max_burst_beats": 8,
                    "ingress_fifo_depth": 4,
                    "cim_num_macros": 4,
                    "split_rw_channels": False,
                },
                {
                    "topology": "shared_bus",
                    "arbiter": "TDMA",
                    "bus_width_bits": 64,
                    "bus_freq_mhz": 600.0,
                    "max_burst_beats": 8,
                    "ingress_fifo_depth": 4,
                    "cim_num_macros": 2,
                    "split_rw_channels": True,
                },
                {
                    "topology": "crossbar",
                    "arbiter": "FP",
                    "bus_width_bits": 256,
                    "bus_freq_mhz": 1000.0,
                    "max_burst_beats": 16,
                    "ingress_fifo_depth": 8,
                    "cim_num_macros": 8,
                    "split_rw_channels": False,
                },
                {
                    "topology": "crossbar",
                    "arbiter": "RR",
                    "bus_width_bits": 512,
                    "bus_freq_mhz": 1200.0,
                    "max_burst_beats": 16,
                    "ingress_fifo_depth": 16,
                    "cim_num_macros": 16,
                    "split_rw_channels": True,
                },
                {
                    "topology": "hierarchical_bus",
                    "arbiter": "DRR",
                    "bus_width_bits": 256,
                    "bus_freq_mhz": 1500.0,
                    "max_burst_beats": 32,
                    "ingress_fifo_depth": 8,
                    "cim_num_macros": 8,
                    "split_rw_channels": True,
                },
                {
                    "topology": "shared_bus",
                    "arbiter": "AXI4_QOS",
                    "bus_width_bits": 256,
                    "bus_freq_mhz": 1000.0,
                    "max_burst_beats": 16,
                    "ingress_fifo_depth": 16,
                    "cim_num_macros": 8,
                    "split_rw_channels": True,
                },
                {
                    "topology": "crossbar",
                    "arbiter": "WRR",
                    "bus_width_bits": 128,
                    "bus_freq_mhz": 1500.0,
                    "max_burst_beats": 16,
                    "ingress_fifo_depth": 8,
                    "cim_num_macros": 4,
                    "split_rw_channels": True,
                },
                {
                    "topology": "hierarchical_bus",
                    "arbiter": "FP",
                    "bus_width_bits": 128,
                    "bus_freq_mhz": 1200.0,
                    "max_burst_beats": 8,
                    "ingress_fifo_depth": 8,
                    "cim_num_macros": 8,
                    "split_rw_channels": True,
                },
                {
                    "topology": "crossbar",
                    "arbiter": "TDMA",
                    "bus_width_bits": 256,
                    "bus_freq_mhz": 800.0,
                    "max_burst_beats": 16,
                    "ingress_fifo_depth": 4,
                    "cim_num_macros": 16,
                    "split_rw_channels": False,
                },
            ]
            self.offset = 0

        def chat_messages_json(
            self,
            messages: list[dict[str, str]],
            timeout_s: float = 45.0,
            replay_key: str | None = None,
            max_tokens: int | None = None,
        ) -> dict[str, object]:
            self.msg_lengths.append(len(messages))
            self.last_user_prompts.append(messages[-1]["content"])
            take = 4 if len(self.msg_lengths) <= 2 else 3
            # Inject one duplicate in batch 0 to confirm deduplication does not break limit
            items = self.pool_cands[self.offset : self.offset + take]
            if self.offset == 0:
                items = [items[0]] + items
            self.offset += take
            return {"candidates": items}

    raw = yaml.safe_load((ROOT / "configs/templates/01_minimal_sanity/template.yaml").read_text(encoding="utf-8"))
    arch = ArchitectureSpec.model_validate(raw["architecture"])
    wl = WorkloadSpec.model_validate(raw["workload"])

    with PersistentSystemCPool(num_workers=1) as pool:
        mock_trace = _MockBatchLLM()
        ev1 = DseEvaluator(base_arch=arch, pool=pool, fixed_workload=wl)
        recs1 = run_trace_guided_hybrid_dse(
            ev1, budget=16, seed=11, warmstart_rounds=12, llm_client=mock_trace, workload_label="sanity", batch_size=4
        )
        assert len(recs1) == 16
        assert mock_trace.msg_lengths == [2, 4, 6]
        assert "Cols:topo,arb,w,f,burst,fifo,cim,split|tp,cost,p99" in mock_trace.last_user_prompts[0]
        assert mock_trace.last_user_prompts[0].index("Workload:") < mock_trace.last_user_prompts[0].index("Seed:11")
        assert "Observed:" in mock_trace.last_user_prompts[1]

        mock_bb = _MockBatchLLM()
        ev2 = DseEvaluator(base_arch=arch, pool=pool, fixed_workload=wl)
        recs2 = run_blackbox_llm_dse(
            ev2, budget=16, seed=11, warmstart_rounds=12, llm_client=mock_bb, workload_label="sanity", batch_size=4
        )
        assert len(recs2) == 16
        assert mock_bb.msg_lengths == [2, 4, 6]


def test_nl2template_multiturn_same_system_and_bridge_prompt() -> None:
    """Verify BridgeConfig prompt coverage, compact ValidationError format, and same-system multi-turn repair."""
    from heterobus.ai.llm_client import LLMClient
    from heterobus.ai.nl2template import (
        NL2TEMPLATE_SYSTEM_PROMPT,
        _deterministic_nl_parse,
        _format_compact_validation_errors,
    )

    assert '"bridge"' in NL2TEMPLATE_SYSTEM_PROMPT
    assert "bridge.local_masters" in NL2TEMPLATE_SYSTEM_PROMPT
    assert "bridge.local_slaves" in NL2TEMPLATE_SYSTEM_PROMPT

    valid_req = _deterministic_nl_parse("128-bit 800MHz hierarchical_bus with AXI4_QOS")
    valid_req["architecture"]["bridge"]["local_masters"] = ["CPU"]
    broken_req = _deterministic_nl_parse("128-bit 800MHz hierarchical_bus with AXI4_QOS")
    broken_req["architecture"]["bridge"]["local_masters"] = ["UNKNOWN_CPU"]

    try:
        SimulationRequest.model_validate(broken_req)
        raise AssertionError("Expected ValidationError")
    except ValidationError as err:
        compact = _format_compact_validation_errors(err)
        assert "ValidationError" in compact
        assert "errors.pydantic.dev" not in compact
        assert '"slaves"' not in compact

    class _MockMultiTurnNL(LLMClient):
        def __init__(self) -> None:
            super().__init__(offline_mode=False, base_url="http://mock", api_key="mock", model="mock")
            self.seen_messages: list[list[dict[str, str]]] = []

        def chat_messages_json(
            self,
            messages: list[dict[str, str]],
            timeout_s: float = 45.0,
            replay_key: str | None = None,
            max_tokens: int | None = None,
        ) -> dict[str, object]:
            self.seen_messages.append([dict(m) for m in messages])
            return broken_req if len(self.seen_messages) == 1 else valid_req

    mock = _MockMultiTurnNL()
    res = NL2TemplateCompiler(llm_client=mock).compile(
        "128-bit 800MHz hierarchical_bus with AXI4_QOS", pool=None, max_repairs=2
    )
    assert res.validation_passed
    assert res.source == "llm_repaired"
    assert res.repair_rounds == 1
    assert len(mock.seen_messages) == 2
    assert len(mock.seen_messages[0]) == 2
    assert len(mock.seen_messages[1]) == 4
    # Same system prompt preserved across initial & repair turns for KV cache reuse
    assert mock.seen_messages[0][0]["content"] == mock.seen_messages[1][0]["content"] == NL2TEMPLATE_SYSTEM_PROMPT
    assert "errors.pydantic.dev" not in mock.seen_messages[1][3]["content"]


def test_llm_client_http_retry_and_atomic_replay_merge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify non-retryable 4xx fails fast, 429 honors Retry-After, and merge_replay_cache writes atomically."""
    import io
    import json
    import time
    import urllib.error
    import urllib.request
    from email.message import Message

    from heterobus.ai.llm_client import LLMClient

    sleep_calls: list[float] = []
    monkeypatch.setattr(time, "sleep", lambda s: sleep_calls.append(float(s)))

    attempts_401 = 0

    def _raise_401(req: object, timeout: float = 0.0) -> object:
        nonlocal attempts_401
        attempts_401 += 1
        raise urllib.error.HTTPError(
            "https://example.invalid/v1/chat/completions",
            401,
            "Unauthorized",
            Message(),
            io.BytesIO(b'{"error":"bad key"}'),
        )

    monkeypatch.setattr(urllib.request, "urlopen", _raise_401)
    c401 = LLMClient(
        base_url="https://example.invalid/v1",
        api_key="bad",
        model="test-model",
        offline_mode=False,
    )
    with pytest.raises(RuntimeError, match="non-retryable HTTP 401"):
        c401.chat_json("sys", "usr")
    assert attempts_401 == 1
    assert sleep_calls == []

    attempts_429 = 0

    class _FakeResp:
        def __init__(self, body: dict[str, object]) -> None:
            self._data = json.dumps(body).encode("utf-8")

        def read(self) -> bytes:
            return self._data

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    def _retry_429_then_ok(req: object, timeout: float = 0.0) -> object:
        nonlocal attempts_429
        attempts_429 += 1
        if attempts_429 == 1:
            hdrs = Message()
            hdrs["Retry-After"] = "0.5"
            raise urllib.error.HTTPError(
                "https://example.invalid/v1/chat/completions",
                429,
                "Too Many Requests",
                hdrs,
                io.BytesIO(b"rate limited"),
            )
        return _FakeResp(
            {
                "model": "test-model-v1",
                "choices": [{"message": {"content": '{"ok": true}'}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            }
        )

    monkeypatch.setattr(urllib.request, "urlopen", _retry_429_then_ok)
    c429 = LLMClient(
        base_url="https://example.invalid/v1",
        api_key="ok",
        model="test-model",
        offline_mode=False,
    )
    res = c429.chat_json("sys", "usr")
    assert res == {"ok": True}
    assert attempts_429 == 2
    assert sleep_calls == [0.5]

    cache_file = tmp_path / "replay_cache.json"
    entry_a = {
        "source": "live",
        "api_model_id": "m1",
        "recorded_at": "2026-12-16T00:00:00Z",
        "request_sha256": "a" * 64,
        "raw_response": {"x": 1},
        "usage": {"prompt_tokens": 1, "completion_tokens": 1},
        "latency_ms": 10.0,
    }
    entry_b = {
        "source": "live",
        "api_model_id": "m1",
        "recorded_at": "2026-12-16T00:00:01Z",
        "request_sha256": "b" * 64,
        "raw_response": {"x": 2},
        "usage": {"prompt_tokens": 2, "completion_tokens": 2},
        "latency_ms": 12.0,
    }
    LLMClient.merge_replay_cache(cache_file, {"k1": entry_a})
    LLMClient.merge_replay_cache(cache_file, {"k2": entry_b})
    merged = json.loads(cache_file.read_text(encoding="utf-8"))
    assert set(merged.keys()) == {"k1", "k2"}
    assert [p.name for p in tmp_path.iterdir()] == ["replay_cache.json"]


def test_worker_pool_env_default_and_executor_reuse(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify default_worker_count respects HETEROBUS_WORKERS and PersistentSystemCPool reuses executor."""
    from heterobus.engine_client.systemc_pool import default_worker_count

    monkeypatch.setenv("HETEROBUS_WORKERS", "3")
    assert default_worker_count() == 3
    monkeypatch.delenv("HETEROBUS_WORKERS", raising=False)
    assert 1 <= default_worker_count() <= 4

    arch, wl = _load_tpl("configs/templates/01_minimal_sanity/template.yaml")
    req = SimulationRequest(architecture=arch, workload=wl)
    with PersistentSystemCPool(num_workers=2) as pool:
        exec_before = pool._executor
        assert exec_before is not None
        res1 = pool.run_batch([req, req])
        res2 = pool.run_batch([req, req])
        assert len(res1) == 2 and len(res2) == 2
        assert pool._executor is exec_before
    assert pool._executor is None


def test_botorch_does_not_leak_global_rng_or_threads() -> None:
    """Verify run_botorch_qnehvi_explorer restores torch thread count and leaves global RNG untouched."""
    import numpy as np
    import torch

    arch, wl = _load_tpl("configs/templates/01_minimal_sanity/template.yaml")
    orig_threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        prev_threads = torch.get_num_threads()
        np.random.seed(12345)
        np_state_before = np.random.get_state()
        torch.manual_seed(67890)
        torch_state_before = torch.get_rng_state()

        with PersistentSystemCPool(num_workers=1) as pool:
            ev = DseEvaluator(base_arch=arch, pool=pool, fixed_workload=wl)
            recs = run_botorch_qnehvi_explorer(ev, budget=4, seed=11, n_init=2)
        assert len(recs) == 4
        assert torch.get_num_threads() == prev_threads
        assert np.array_equal(np.random.get_state()[1], np_state_before[1])
        assert torch.equal(torch.get_rng_state(), torch_state_before)
    finally:
        torch.set_num_threads(orig_threads)


def test_arbiter_template_05_loads_and_simulates() -> None:
    """Verify externalized 05_arbiter_heavy_contention template loads and runs in SystemC AT."""
    arch, wl = _load_tpl("configs/templates/05_arbiter_heavy_contention/template.yaml")
    assert arch.split_rw_channels is False
    assert len(wl.tasks) == 24
    with PersistentSystemCPool(num_workers=1) as pool:
        res = pool.run(SimulationRequest(architecture=arch, workload=wl))
    assert res.status == "ok"
    assert res.total_transactions > 0


def test_campaign_dispatch_summary_and_session_extract(tmp_path: Path) -> None:
    """Verify dispatch_algorithm, summarize_campaign, EvalRecord roundtrip, and session extraction."""
    import json

    from heterobus.ai.llm_client import LLMClient
    from heterobus.dse.campaign import dispatch_algorithm, summarize_campaign
    from heterobus.dse.space import EvalRecord

    arch, wl = _load_tpl("configs/templates/01_minimal_sanity/template.yaml")
    with PersistentSystemCPool(num_workers=1) as pool:
        raw_records: dict[str, list[list[EvalRecord]]] = {"Sobol": [], "Rule-Trace-Hybrid": []}
        for seed in (11, 22):
            ev_s = DseEvaluator(base_arch=arch, pool=pool, fixed_workload=wl)
            recs_s = dispatch_algorithm("Sobol", ev_s, budget=4, seed=seed)
            assert len(recs_s) == 4
            raw_records["Sobol"].append(recs_s)

            ev_r = DseEvaluator(base_arch=arch, pool=pool, fixed_workload=wl)
            recs_r = dispatch_algorithm(
                "Rule-Trace-Hybrid", ev_r, budget=4, seed=seed, warmstart_rounds=2
            )
            assert len(recs_r) == 4
            raw_records["Rule-Trace-Hybrid"].append(recs_r)

    roundtrip = EvalRecord.from_summary_dict(raw_records["Sobol"][0][0].to_summary_dict())
    assert roundtrip.design == raw_records["Sobol"][0][0].design
    assert roundtrip.eval_idx == raw_records["Sobol"][0][0].eval_idx

    summary = summarize_campaign(
        ["Sobol", "Rule-Trace-Hybrid"], [11, 22], budget=4, raw_records=raw_records
    )
    assert summary.primary_hybrid_name == "Rule-Trace-Hybrid"
    assert "Sobol" in summary.holm_p_values_vs_hybrid
    assert summary.knee_point is not None

    with pytest.raises(ValueError, match="Unknown DSE algorithm"):
        dispatch_algorithm("Trace-Rule-Hybrid", ev_s, budget=2, seed=1)

    sess_file = tmp_path / "sess.jsonl"
    sess_file.write_text(
        json.dumps(
            {
                "key": "abc123",
                "api_model_id": "test-model",
                "recorded_at": "2026-12-16T00:00:00Z",
                "request_sha256": "c" * 64,
                "raw_response": {"ok": True},
                "usage": {"prompt_tokens": 5, "completion_tokens": 3},
                "latency_ms": 12.5,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    extracted = LLMClient.session_jsonl_to_replay_entries(sess_file)
    assert list(extracted.keys()) == ["abc123"]
    assert extracted["abc123"]["source"] == "live"


def test_dashboard_builder_template_and_real_repair_log(tmp_path: Path) -> None:
    """Verify dashboard template rendering, dynamic seed header, and NL2Template repair logs."""
    import json

    from heterobus.viz.dashboard_builder import build_audit_dashboard_html

    out_html = tmp_path / "dash.html"
    build_audit_dashboard_html(
        out_html=out_html,
        figures_dir=ROOT / "results" / "figures",
        summary_stats=None,
        embed_base64=False,
        results_dir=ROOT / "results",
    )
    html_txt = out_html.read_text(encoding="utf-8")
    for unresolved in ("__KPI_HTML__", "__NL_REPAIR_HTML__", "__DSE_CLIENT_JSON__", "{{"):
        assert unresolved not in html_txt
    assert "5-Seed" not in html_txt
    assert "四象限时间轴归因" not in html_txt
    assert "六态正交挂钟时间归因" in html_txt
    assert "featured_self_repair_trace" not in html_txt

    rep = json.loads((ROOT / "results" / "nl2template_benchmark_report.json").read_text(encoding="utf-8"))
    repaired = [c for c in rep.get("cases", []) if int(c.get("repair_rounds", 0)) > 0]
    if repaired:
        assert any(str(c["id"]) in html_txt for c in repaired)
        assert "code-pane" in html_txt


def test_holm_bonferroni_preserves_nan() -> None:
    import math

    from heterobus.dse.pareto_metrics import holm_bonferroni_adjust, wilcoxon_ranksum_test

    adj = holm_bonferroni_adjust({"a": 0.01, "b": float("nan"), "c": 0.04})
    assert math.isnan(adj["b"])
    assert adj["a"] == pytest.approx(0.02)
    assert adj["c"] == pytest.approx(0.04)

    stat, pval = wilcoxon_ranksum_test([], [1.0])
    assert math.isnan(stat) and pval == 1.0


def test_llm_client_url_validation_and_thread_safety(monkeypatch: pytest.MonkeyPatch) -> None:
    import json
    import threading
    import urllib.request

    from heterobus.ai.llm_client import LLMClient

    with pytest.raises(ValueError, match="http:// or https://"):
        LLMClient(base_url="file:///etc/passwd", api_key="k", model="m", offline_mode=False)

    with pytest.raises(ValueError, match="http:// or https://"):
        LLMClient(base_url="ftp://example.invalid/v1", api_key="k", model="m", offline_mode=False)

    class _FakeResp:
        def read(self) -> bytes:
            return json.dumps(
                {
                    "model": "m-v1",
                    "choices": [{"message": {"content": '{"ok": true}'}}],
                    "usage": {"prompt_tokens": 3, "completion_tokens": 2},
                }
            ).encode("utf-8")

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=0.0: _FakeResp())
    client = LLMClient(
        base_url="https://example.invalid/v1", api_key="k", model="m", offline_mode=False
    )

    def _call(i: int) -> None:
        client.chat_json("sys", f"usr-{i}")

    threads = [threading.Thread(target=_call, args=(i,)) for i in range(12)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    tel = client.telemetry_summary()
    assert tel["total_calls"] == 12
    assert tel["total_prompt_tokens"] == 36
    assert tel["total_completion_tokens"] == 24


def test_dashboard_xss_escaping_and_single_pass_replace(tmp_path: Path) -> None:
    import json

    from heterobus.viz.dashboard_builder import _safe_script_json, build_audit_dashboard_html

    escaped = _safe_script_json({"x": "</script><!--\u2028\u2029"})
    assert "</" not in escaped
    assert "<!--" not in escaped
    assert "\u2028" not in escaped and "\u2029" not in escaped

    fake_res = tmp_path / "results"
    (fake_res / "figures").mkdir(parents=True)
    (fake_res / "nl2template_benchmark_report.json").write_text(
        json.dumps(
            {
                "total_cases": "<img src=x onerror=alert(1)>",
                "api_models_seen": ["test"],
                "category_breakdown": {},
                "cases": [],
            }
        ),
        encoding="utf-8",
    )
    out = tmp_path / "xss.html"
    build_audit_dashboard_html(out, fake_res / "figures", results_dir=fake_res)
    txt = out.read_text(encoding="utf-8")
    assert "<img src=x onerror=alert(1)>" not in txt
    assert "innerHTML = rows.join" not in txt
    assert "innerHTML = items.map" not in txt


def test_check_claims_rejects_traversal_and_works_with_optimize() -> None:
    import subprocess
    import sys

    proc = subprocess.run(
        [sys.executable, "-O", str(ROOT / "tools" / "check_claims.py")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_simpy_oracle_reports_deadlock() -> None:
    from heterobus.oracles.simpy_reference_bus import run_aligned_simpy_bus
    from heterobus.schemas import MappingSpec, SimulationOptions

    raw_arch = ArchitectureSpec(
        masters=[MasterConfig(id="CPU", kind="CPU")],
        slaves=[SlaveConfig(id="SRAM", kind="SimpleSRAM", base_addr=0, size_bytes=65536)],
    )
    wl = WorkloadSpec(
        name="dl",
        tasks=[
            TaskNode(id="t0", master_id="CPU", slave_id="SRAM", base_addr=0, total_bytes=64, deps=["t1"]),
            TaskNode(id="t1", master_id="CPU", slave_id="SRAM", base_addr=64, total_bytes=64),
        ],
    )
    req = SimulationRequest.model_construct(
        schema_version=2,
        architecture=raw_arch,
        workload=wl,
        mapping=MappingSpec(),
        options=SimulationOptions(),
    )
    res = run_aligned_simpy_bus(req)
    assert res.status == "deadlock"
    assert "t0" in res.error_message


def test_nn_compiler_multi_slave_cursors_and_capacity_error() -> None:
    from heterobus.workloads.nn_dag_compiler import NNLayerEntry

    arch = ArchitectureSpec(
        masters=[MasterConfig(id="VPU", kind="VPU")],
        slaves=[
            SlaveConfig(id="SRAM_A", kind="SimpleSRAM", base_addr=0, size_bytes=65536),
            SlaveConfig(id="SRAM_B", kind="SimpleSRAM", base_addr=65536, size_bytes=65536),
            SlaveConfig(id="DRAM", kind="BankedDRAM", base_addr=131072, size_bytes=65536),
        ],
    )
    layers = [
        NNLayerEntry("l0", "pool", "VPU", 0, 1024, 1024, 1000, slave_act="SRAM_A", reuse_steps=1),
        NNLayerEntry("l1", "pool", "VPU", 0, 1024, 1024, 1000, slave_act="SRAM_B", reuse_steps=1),
        NNLayerEntry("l2", "pool", "VPU", 0, 1024, 1024, 1000, slave_act="SRAM_A", reuse_steps=1),
    ]
    wl, _ = compile_nn_layers_to_dag("multi_sram", layers, arch)
    a_addrs = [t.base_addr for t in wl.tasks if t.slave_id == "SRAM_A"]
    b_addrs = [t.base_addr for t in wl.tasks if t.slave_id == "SRAM_B"]
    assert len(set(a_addrs)) == len(a_addrs)
    assert all(65536 <= x < 131072 for x in b_addrs)

    huge = [NNLayerEntry("h", "pool", "VPU", 0, 131072, 64, 100, slave_act="SRAM_A", reuse_steps=1)]
    with pytest.raises(ValueError, match="exceeds slave"):
        compile_nn_layers_to_dag("too_big", huge, arch)


def test_schemas_path_traversal_and_deep_dag_iterative() -> None:
    from heterobus.schemas import SimulationOptions

    with pytest.raises(ValidationError):
        SimulationOptions(trace_json_path="../evil.json")
    with pytest.raises(ValidationError):
        SimulationOptions(vcd_path="bad.txt")

    deep_tasks = [
        TaskNode(
            id=f"t{i}",
            master_id="CPU",
            slave_id="SRAM",
            base_addr=0,
            total_bytes=64,
            deps=[f"t{i - 1}"] if i > 0 else [],
        )
        for i in range(1200)
    ]
    wl = WorkloadSpec(name="deep_dag", tasks=deep_tasks)
    assert len(wl.tasks) == 1200


def test_schemas_hierarchical_backbone_to_local_rejected() -> None:
    from heterobus.schemas.architecture import BridgeConfig

    arch = ArchitectureSpec(
        topology="hierarchical_bus",
        bridge=BridgeConfig(local_masters=["CPU"], local_slaves=["LSRAM"]),
        masters=[MasterConfig(id="CPU", kind="CPU"), MasterConfig(id="CIM", kind="CIM")],
        slaves=[
            SlaveConfig(id="LSRAM", kind="SimpleSRAM", base_addr=0, size_bytes=65536),
            SlaveConfig(id="DRAM", kind="BankedDRAM", base_addr=65536, size_bytes=65536),
        ],
    )
    wl = WorkloadSpec(
        name="bad_dir",
        tasks=[TaskNode(id="t0", master_id="CIM", slave_id="LSRAM", base_addr=0, total_bytes=64)],
    )
    with pytest.raises(ValidationError, match="reverse bridge path"):
        SimulationRequest(architecture=arch, workload=wl)


def test_result_schema_extra_forbid_and_status_literal() -> None:
    from heterobus.schemas.result import SimulationResult

    with pytest.raises(ValidationError):
        SimulationResult.model_validate({"status": "mystery"})
    with pytest.raises(ValidationError):
        SimulationResult.model_validate({"status": "ok", "unexpected_field": 123})


def test_pool_closed_guard_and_invalid_timeout() -> None:
    arch, wl = _load_tpl("configs/templates/01_minimal_sanity/template.yaml")
    req = SimulationRequest(architecture=arch, workload=wl)
    pool = PersistentSystemCPool(num_workers=1)
    with pytest.raises(ValueError, match="timeout_s"):
        pool.run(req, timeout_s=float("nan"))
    pool.close()
    with pytest.raises(RuntimeError, match="closed"):
        pool.run(req)


def test_parse_llm_design_point_rejects_bool_and_invalid_split() -> None:
    from heterobus.ai.hybrid_warmstart_dse import _parse_llm_design_point

    base = {
        "topology": "shared_bus",
        "arbiter": "RR",
        "bus_width_bits": 128,
        "bus_freq_mhz": 1000.0,
        "max_burst_beats": 16,
        "ingress_fifo_depth": 8,
        "cim_num_macros": 4,
        "split_rw_channels": True,
    }
    assert _parse_llm_design_point(base) is not None
    bad_split = dict(base, split_rw_channels="maybe")
    assert _parse_llm_design_point(bad_split) is None
    bad_bool = dict(base, bus_width_bits=True)
    assert _parse_llm_design_point(bad_bool) is None


def test_utf8_chinese_trace_and_vcd_paths(tmp_path: Path) -> None:
    import json

    from heterobus.schemas import SimulationOptions

    cn_dir = tmp_path / "中文路径_测试"
    cn_dir.mkdir(parents=True, exist_ok=True)
    trace_path = cn_dir / "轨迹_输出.json"
    vcd_path = cn_dir / "波形_输出.vcd"

    arch, wl = _load_tpl("configs/templates/01_minimal_sanity/template.yaml")
    req = SimulationRequest(
        architecture=arch,
        workload=wl,
        options=SimulationOptions(
            trace_json_path=str(trace_path),
            vcd_path=str(vcd_path),
        ),
    )
    with PersistentSystemCPool(num_workers=1) as pool:
        res = pool.run(req)
    assert res.status == "ok"
    assert trace_path.is_file()
    trace_data = json.loads(trace_path.read_text(encoding="utf-8"))
    assert trace_data.get("traceEvents")
    assert vcd_path.is_file()
    vcd_text = vcd_path.read_text(encoding="utf-8")
    assert "$enddefinitions" in vcd_text
    assert "active_master" in vcd_text


def test_worker_popen_uses_utf8_and_no_window_on_win32(monkeypatch: pytest.MonkeyPatch) -> None:
    import io
    import subprocess
    import sys
    from typing import Any

    from heterobus.engine_client import systemc_pool

    captured: dict[str, Any] = {}
    create_no_window = 0x08000000

    class _FakeProc:
        pid = 12345

        def __init__(self, args: Any, **kwargs: Any) -> None:
            captured["args"] = args
            captured.update(kwargs)
            self.stdin = io.StringIO()
            self.stdout = io.StringIO('{"hello":{"schema_version":2,"protocol":"ndjson-v2"}}\n')
            self.stderr = io.StringIO("")

        def poll(self) -> int:
            return 0

        def wait(self, timeout: float | None = None) -> int:
            return 0

    monkeypatch.setattr(subprocess, "Popen", _FakeProc)
    monkeypatch.setattr(subprocess, "CREATE_NO_WINDOW", create_no_window, raising=False)
    monkeypatch.setattr(sys, "platform", "win32")

    handle = systemc_pool._WorkerHandle(Path("dummy_worker.exe"))
    handle.close()

    assert captured["encoding"] == "utf-8"
    assert captured["errors"] == "replace"
    assert captured["creationflags"] == create_no_window
