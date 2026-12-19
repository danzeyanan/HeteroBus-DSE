"""Unified CLI entrypoint (`heterobus`) for doctor, schema export, parity, DSE, and thesis reproduction."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import yaml

from heterobus.ai.nl2template import NL2TemplateCompiler
from heterobus.analysis.bottleneck_analyzer import diagnose_bottlenecks
from heterobus.analysis.crossover_detector import sweep_crossover_phase_diagram
from heterobus.analysis.parity import verify_zero_contention_parity
from heterobus.analytical.cost_proxy import load_cost_weights
from heterobus.dse.campaign import CampaignSummary, export_campaign_json, run_multi_seed_campaign
from heterobus.dse.space import DseEvaluator
from heterobus.engine_client.systemc_pool import PersistentSystemCPool, find_worker_binary
from heterobus.oracles.simpy_reference_bus import run_aligned_simpy_bus
from heterobus.schemas import (
    ArchitectureSpec,
    SimulationOptions,
    SimulationRequest,
    WorkloadSpec,
    export_json_schemas,
)
from heterobus.viz.plots import (
    plot_fig1_speed_accuracy,
    plot_fig2_topology_comparison,
    plot_fig3_arbiter_fairness_latency,
    plot_fig4_cim_tiling_cliff,
    plot_fig5_crossover_phase_diagram,
    plot_fig6_four_quadrant,
    plot_fig7_pareto_topsis,
    plot_fig8_hv_convergence,
    write_html_audit_dashboard,
)
from heterobus.workloads.nn_dag_compiler import (
    NNLayerEntry,
    compile_nn_layers_to_dag,
    load_nn_layers,
)


def _project_root() -> Path:
    env_root = os.environ.get("HETEROBUS_PROJECT_ROOT", "").strip()
    if env_root:
        p = Path(env_root)
        if (p / "configs").is_dir():
            return p
    default_root = Path(__file__).resolve().parents[2]
    candidates = [
        default_root,
        Path.cwd(),
        *list(Path.cwd().parents)[:3],
        Path.cwd() / "04_完整代码与实验数据" / "heterobus_dse",
    ]
    for c in candidates:
        if (c / "configs").is_dir():
            return c
    return default_root


def _load_template(
    root: Path, rel_path: str
) -> tuple[ArchitectureSpec, WorkloadSpec, tuple[str, list[NNLayerEntry]] | None]:
    raw = yaml.safe_load((root / rel_path).read_text(encoding="utf-8"))
    arch = ArchitectureSpec.model_validate(raw["architecture"])
    nn_layers: tuple[str, list[NNLayerEntry]] | None = None
    if "nn_layers_file" in raw:
        nn_layers = load_nn_layers(root / raw["nn_layers_file"])
        wl, _ = compile_nn_layers_to_dag(nn_layers[0], nn_layers[1], arch)
    else:
        wl = WorkloadSpec.model_validate(raw["workload"])
    return arch, wl, nn_layers


def cmd_doctor() -> int:
    root = _project_root()
    worker = find_worker_binary(root)
    print(f"[doctor] Project root : {root}")
    print(f"[doctor] SystemC worker: {worker}")
    arch, wl, _ = _load_template(root, "configs/templates/01_minimal_sanity/template.yaml")
    with PersistentSystemCPool(num_workers=1, binary_path=worker) as pool:
        rep = verify_zero_contention_parity(SimulationRequest(architecture=arch, workload=wl), pool)
    print(
        f"[doctor] Tri-party 0-ps parity: {'PASS' if rep.passed else 'FAIL'} "
        f"(Analytical={rep.analytical_total_ps} ps, SystemC_AT={rep.systemc_at_total_ps} ps, "
        f"SimPy={rep.simpy_total_ps} ps)"
    )
    return 0 if rep.passed else 1


def _run_sim_figures(
    root: Path,
    pool: PersistentSystemCPool,
    figures_dir: Path,
    traces_dir: Path,
) -> dict[str, Any]:
    arch01, wl01, _ = _load_template(root, "configs/templates/01_minimal_sanity/template.yaml")
    parity_rep = verify_zero_contention_parity(SimulationRequest(architecture=arch01, workload=wl01), pool)
    if not parity_rep.passed:
        raise RuntimeError(f"Parity check failed: {parity_rep}")

    arch_vis, wl_vis, _ = _load_template(root, "configs/templates/02_edge_vision_resnet/template.yaml")
    arch_llm, wl_llm, layers_llm = _load_template(root, "configs/templates/03_edge_llm_decode/template.yaml")
    arch_rt, wl_rt, _ = _load_template(root, "configs/templates/04_realtime_mixed_criticality/template.yaml")
    arch_arb, wl_arb, _ = _load_template(root, "configs/templates/05_arbiter_heavy_contention/template.yaml")

    # Fig 1: SystemC AT vs SystemC LT vs SimPy (Kernel vs E2E)
    req_at = SimulationRequest(architecture=arch_vis.model_copy(update={"tlm_mode": "TLM_AT"}), workload=wl_vis)
    req_lt = SimulationRequest(architecture=arch_vis.model_copy(update={"tlm_mode": "TLM_LT"}), workload=wl_vis)
    t0_at = time.perf_counter()
    res_at = pool.run(req_at)
    e2e_at_ms = (time.perf_counter() - t0_at) * 1000.0

    t0_lt = time.perf_counter()
    res_lt = pool.run(req_lt)
    e2e_lt_ms = (time.perf_counter() - t0_lt) * 1000.0

    t0_sp = time.perf_counter()
    res_sp = run_aligned_simpy_bus(req_at)
    e2e_sp_ms = (time.perf_counter() - t0_sp) * 1000.0

    bench_data: dict[str, dict[str, float]] = {
        "SystemC AT": {
            "wall_time_ms": res_at.wall_time_ms,
            "kernel_wall_ms": res_at.wall_time_ms,
            "e2e_wall_ms": e2e_at_ms,
            "throughput_gbps": res_at.system_throughput_gbps,
        },
        "SystemC LT": {
            "wall_time_ms": res_lt.wall_time_ms,
            "kernel_wall_ms": res_lt.wall_time_ms,
            "e2e_wall_ms": e2e_lt_ms,
            "throughput_gbps": res_lt.system_throughput_gbps,
        },
        "SimPy Aligned": {
            "wall_time_ms": res_sp.wall_time_ms,
            "kernel_wall_ms": res_sp.wall_time_ms,
            "e2e_wall_ms": e2e_sp_ms,
            "throughput_gbps": res_sp.system_throughput_gbps,
        },
    }
    plot_fig1_speed_accuracy(bench_data, figures_dir)

    # Perfetto Chrome Trace JSON + SystemC VCD waveform for Edge-LLM Crossbar AT
    trace_json = traces_dir / "edge_llm_crossbar_at.trace.json"
    vcd_file = traces_dir / "edge_llm_crossbar_at.vcd"
    arch_llm_xbar = arch_llm.model_copy(deep=True)
    arch_llm_xbar.topology = "crossbar"
    pool.run(
        SimulationRequest(
            architecture=arch_llm_xbar,
            workload=wl_llm,
            options=SimulationOptions(
                trace_json_path=str(trace_json),
                vcd_path=str(vcd_file),
            ),
        )
    )

    # Fig 2 & Fig 6: 3 Topologies x 3 Heterogeneous Scenarios + 6-state attribution
    topo_data: dict[str, dict[str, dict[str, float]]] = {}
    quad_data: dict[str, dict[str, float]] = {}
    for sc_name, sc_arch, sc_wl in [
        ("Edge-Vision (ResNet-18)", arch_vis, wl_vis),
        ("Edge-LLM (TinyLlama)", arch_llm, wl_llm),
        ("Realtime Mixed-Crit", arch_rt, wl_rt),
    ]:
        topo_data[sc_name] = {}
        for topo in ("shared_bus", "hierarchical_bus", "crossbar"):
            a = sc_arch.model_copy(deep=True)
            a.topology = topo
            r = pool.run(SimulationRequest(architecture=a, workload=sc_wl))
            cpu_m = r.masters.get("CPU")
            topo_data[sc_name][topo] = {
                "throughput_gbps": r.system_throughput_gbps,
                "cpu_p99_ns": cpu_m.p99_latency_ns if cpu_m else 0.0,
            }
            if sc_name == "Edge-LLM (TinyLlama)":
                quad_data[f"LLM-{topo}"] = diagnose_bottlenecks(a, r).quadrants
    a_ost = arch_rt.model_copy(deep=True)
    for m in a_ost.masters:
        m.max_outstanding = 1
    r_ost = pool.run(SimulationRequest(architecture=a_ost, workload=wl_rt))
    quad_data["RT-OutStall(M=1)"] = diagnose_bottlenecks(a_ost, r_ost).quadrants
    plot_fig2_topology_comparison(topo_data, figures_dir)
    plot_fig6_four_quadrant(quad_data, figures_dir)

    # Fig 3: 6 Arbiters Fairness vs CPU P99 under Heavy Mixed-Criticality Shared-Bus Contention
    arb_data: dict[str, dict[str, float]] = {}
    for arb in ("FP", "RR", "WRR", "DRR", "TDMA", "AXI4_QOS"):
        a = arch_arb.model_copy(deep=True)
        a.arbiter = arb
        r = pool.run(SimulationRequest(architecture=a, workload=wl_arb))
        cpu_m = r.masters.get("CPU")
        arb_data[arb] = {
            "jains_fairness": r.jains_fairness_index,
            "cpu_p99_ns": cpu_m.p99_latency_ns if cpu_m else 0.0,
        }
    plot_fig3_arbiter_fairness_latency(arb_data, figures_dir)

    # Fig 4: CIM Capacity-Constrained Weight Tiling Cliff (Edge-LLM)
    if layers_llm is None:
        raise RuntimeError("Edge-LLM template must define nn_layers_file for Fig 4.")
    cim_sweep: list[dict[str, float]] = []
    for n_macros in (1, 2, 4, 8, 16, 32):
        a = arch_llm.model_copy(deep=True)
        for m in a.masters:
            if m.kind == "CIM" and m.cim_macro is not None:
                m.cim_macro.num_macros = n_macros
        wl_c, comp_meta = compile_nn_layers_to_dag(layers_llm[0], layers_llm[1], a)
        r = pool.run(SimulationRequest(architecture=a, workload=wl_c))
        cim_sweep.append(
            {
                "num_macros": float(n_macros),
                "cim_capacity_kb": comp_meta["cim_capacity_bytes"] / 1024.0,
                "total_tiles": comp_meta["total_tiles"],
                "weight_reload_ratio": r.cim_weight_reload_ratio,
                "throughput_gbps": r.system_throughput_gbps,
            }
        )
    plot_fig4_cim_tiling_cliff(cim_sweep, figures_dir)

    # Fig 5: 2D Crossover Phase Diagram
    phase_cells = sweep_crossover_phase_diagram(
        base_arch=arch_rt,
        base_workload=wl_rt,
        pool=pool,
        widths=[32, 64, 128, 256, 512],
        compute_scales=[1.0, 8.0, 24.0, 64.0, 160.0],
    )
    plot_fig5_crossover_phase_diagram(phase_cells, figures_dir)

    return {
        "parity_rep": parity_rep,
        "bench_data": bench_data,
        "trace_json": trace_json,
        "vcd_file": vcd_file,
        "topo_data": topo_data,
        "quad_data": quad_data,
        "arb_data": arb_data,
        "cim_sweep": cim_sweep,
        "arch_llm": arch_llm,
        "layers_llm": layers_llm,
    }


def _run_dse_figures(
    root: Path,
    pool: PersistentSystemCPool,
    out_dir: Path,
    figures_dir: Path,
    budget: int,
    seeds: list[int],
    arch_llm: ArchitectureSpec,
    layers_llm: tuple[str, list[NNLayerEntry]],
) -> CampaignSummary:
    cost_weights = load_cost_weights(root / "configs/calibration/default_cost_weights.yaml")
    algos = [
        "Sobol",
        "NSGA-II",
        "MOTPE",
        "BoTorch-qNEHVI",
        "BlackBox-1Opt",
        "Rule-Trace-Hybrid",
    ]
    campaign = run_multi_seed_campaign(
        evaluator_factory=lambda: DseEvaluator(
            base_arch=arch_llm,
            pool=pool,
            nn_layers=layers_llm,
            cost_weights=cost_weights,
            shared_cache=None,
            max_layers=5,
        ),
        algorithms=algos,
        seeds=seeds,
        budget=budget,
        db_path=out_dir / "dse_campaign.sqlite",
        workload_label="Edge-LLM Decode (5-layer)",
    )
    export_campaign_json(campaign, out_dir / "dse_campaign_summary.json")
    plot_fig7_pareto_topsis(campaign, figures_dir)
    plot_fig8_hv_convergence(campaign, figures_dir)
    return campaign


def cmd_dashboard(out_dir: Path, embed_base64: bool = False) -> int:
    figures_dir = out_dir / "figures"
    audit_path = out_dir / "audit_summary.json"
    summary_stats: dict[str, Any] = (
        json.loads(audit_path.read_text(encoding="utf-8")) if audit_path.is_file() else {}
    )
    out_html = write_html_audit_dashboard(
        out_dir / "dashboard.html",
        figures_dir,
        summary_stats,
        embed_base64=embed_base64,
    )
    print(f"[dashboard] Wrote {out_html}")
    return 0


def cmd_reproduce(out_dir: Path, budget: int, seeds: list[int], skip_dse: bool = False) -> int:
    if budget < 1:
        raise ValueError(f"budget must be >= 1, got {budget}")
    if not seeds:
        raise ValueError("seeds must be non-empty")
    root = _project_root()
    export_json_schemas(root / "schemas")
    figures_dir = out_dir / "figures"
    traces_dir = out_dir / "traces"
    figures_dir.mkdir(parents=True, exist_ok=True)
    traces_dir.mkdir(parents=True, exist_ok=True)

    campaign: CampaignSummary | None = None
    with PersistentSystemCPool() as pool:
        sim_ctx = _run_sim_figures(root, pool, figures_dir, traces_dir)
        if not skip_dse:
            campaign = _run_dse_figures(
                root,
                pool,
                out_dir,
                figures_dir,
                budget,
                seeds,
                sim_ctx["arch_llm"],
                sim_ctx["layers_llm"],
            )
        nl_res = NL2TemplateCompiler().compile(
            "Build a 256-bit 1200MHz crossbar SoC with AXI4_QOS for Edge-LLM decode",
            pool=pool,
            allow_rule_fallback=True,
        )
        if not nl_res.smoke_sim_ok:
            raise RuntimeError(f"NL2Template smoke check failed: {nl_res.guardrail_log}")

    parity_rep = sim_ctx["parity_rep"]
    bench_data = sim_ctx["bench_data"]
    trace_json = sim_ctx["trace_json"]
    vcd_file = sim_ctx["vcd_file"]
    kernel_speedup = bench_data["SimPy Aligned"]["kernel_wall_ms"] / max(
        bench_data["SystemC AT"]["kernel_wall_ms"], 0.01
    )
    e2e_speedup = bench_data["SimPy Aligned"]["e2e_wall_ms"] / max(
        bench_data["SystemC AT"]["e2e_wall_ms"], 0.01
    )
    summary_stats: dict[str, Any] = {
        "Tri-Party 0-ps Parity (SystemC AT vs Analytical vs SimPy)": (
            f"PASS (0 ps error; total={parity_rep.analytical_total_ps} ps)"
        ),
        "SystemC AT (QuickThreads) vs Aligned SimPy Speedup (ResNet-18)": (
            f"Kernel {kernel_speedup:.2f}x / E2E {e2e_speedup:.2f}x "
            f"(AT_kernel={bench_data['SystemC AT']['kernel_wall_ms']:.2f} ms, "
            f"AT_e2e={bench_data['SystemC AT']['e2e_wall_ms']:.2f} ms, "
            f"SimPy={bench_data['SimPy Aligned']['e2e_wall_ms']:.2f} ms)"
        ),
        "Perfetto Trace & VCD Waveform": f"Generated ({trace_json.name}, {vcd_file.name})",
        "NL2Template Guardrail": (
            f"PASS (source={nl_res.source}, repairs={nl_res.repair_rounds}, smoke_ok={nl_res.smoke_sim_ok})"
        ),
        "Physical Metrics Snapshot": {
            "fig1": bench_data,
            "fig2": sim_ctx["topo_data"],
            "fig3": sim_ctx["arb_data"],
            "fig4": sim_ctx["cim_sweep"],
            "fig6": sim_ctx["quad_data"],
        },
    }
    if campaign is not None:
        hyb_key = campaign.primary_hybrid_name or "Rule-Trace-Hybrid"
        hyb_hvs = campaign.final_hvs[hyb_key]
        sobol_hvs = campaign.final_hvs["Sobol"]
        qnehvi_hvs = campaign.final_hvs["BoTorch-qNEHVI"]
        kp = campaign.knee_point
        kp_jains = kp.result.jains_fairness_index if (kp and kp.result) else 0.0
        summary_stats[f"{hyb_key} Mean HV ({len(seeds)} seeds, N={budget})"] = (
            f"{sum(hyb_hvs)/len(hyb_hvs):.4f} vs BoTorch-qNEHVI {sum(qnehvi_hvs)/len(qnehvi_hvs):.4f} "
            f"(p={campaign.p_values_vs_hybrid.get('BoTorch-qNEHVI', 1.0):.4f}, "
            f"A12={campaign.a12_vs_hybrid.get('BoTorch-qNEHVI', 0.5):.3f}), "
            f"Sobol {sum(sobol_hvs)/len(sobol_hvs):.4f} "
            f"(p={campaign.p_values_vs_hybrid.get('Sobol', 1.0):.4f}, "
            f"A12={campaign.a12_vs_hybrid.get('Sobol', 0.5):.3f})"
        )
        summary_stats["TOPSIS Recommended Knee-Point"] = (
            f"{kp.design.topology} / {kp.design.arbiter} / {kp.design.bus_width_bits}b@{kp.design.bus_freq_mhz:.0f}MHz / "
            f"CIM={kp.design.cim_num_macros} macros "
            f"(TP={kp.throughput_gbps:.2f} GB/s, Cost Proxy={kp.normalized_cost:.3f}, "
            f"CPU P99={kp.cpu_p99_ns:.2f} ns, Jain={kp_jains:.3f})"
            if kp
            else "N/A"
        )

    (out_dir / "audit_summary.json").write_text(
        json.dumps(summary_stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    write_html_audit_dashboard(out_dir / "dashboard.html", figures_dir, summary_stats)
    print(f"[reproduce] Complete! Figures & dashboard written to {out_dir}")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(prog="heterobus", description="HeteroBus-DSE v2 CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("doctor", help="Check toolchain and run 0-ps tri-party parity check")

    p_rep = sub.add_parser("reproduce", help="Reproduce thesis figures and DSE audit report")
    p_rep.add_argument("--out-dir", type=Path, default=_project_root() / "results")
    p_rep.add_argument("--budget", type=int, default=40)
    p_rep.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33, 44, 55])
    p_rep.add_argument("--skip-dse", action="store_true", help="Only regenerate simulation figures Fig 1-6 and dashboard")

    p_dash = sub.add_parser("dashboard", help="Rebuild audit dashboard HTML from existing results")
    p_dash.add_argument("--out-dir", type=Path, default=_project_root() / "results")
    p_dash.add_argument("--embed-base64", action="store_true")

    args = parser.parse_args()
    if args.cmd == "doctor":
        raise SystemExit(cmd_doctor())
    if args.cmd == "reproduce":
        raise SystemExit(cmd_reproduce(args.out_dir, args.budget, args.seeds, skip_dse=args.skip_dse))
    if args.cmd == "dashboard":
        raise SystemExit(cmd_dashboard(args.out_dir, embed_base64=args.embed_base64))


if __name__ == "__main__":
    main()
