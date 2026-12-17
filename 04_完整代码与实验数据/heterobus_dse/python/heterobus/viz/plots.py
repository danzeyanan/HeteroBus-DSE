"""Publication-grade 8-figure generator (300 DPI PNG/PDF/SVG) + HTML audit report."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from heterobus.analysis.crossover_detector import PhaseCell
from heterobus.dse.campaign import CampaignSummary
from heterobus.viz.dashboard_builder import build_audit_dashboard_html

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "figure.dpi": 300,
    }
)


def _save_multi(fig: Figure, out_dir: Path, stem: str) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for ext in ("png", "pdf", "svg"):
        p = out_dir / f"{stem}.{ext}"
        fig.savefig(p, dpi=300, bbox_inches="tight")
        paths.append(p)
    plt.close(fig)
    return paths


def plot_fig1_speed_accuracy(
    bench_data: dict[str, dict[str, float]],
    out_dir: Path,
) -> list[Path]:
    """Fig 1: SystemC AT vs SystemC LT vs Aligned SimPy (Kernel vs End-to-End & Throughput)."""
    engines = list(bench_data.keys())
    kernel_ms = [bench_data[e].get("kernel_wall_ms", bench_data[e]["wall_time_ms"]) for e in engines]
    e2e_ms = [bench_data[e].get("e2e_wall_ms", bench_data[e]["wall_time_ms"]) for e in engines]
    tps = [bench_data[e]["throughput_gbps"] for e in engines]
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.9))
    x = np.arange(len(engines))
    w = 0.36
    b1 = ax1.bar(x - w / 2, kernel_ms, width=w, color="#1f77b4", edgecolor="#222", linewidth=0.7, label="Kernel Time")
    b2 = ax1.bar(x + w / 2, e2e_ms, width=w, color="#9ecae1", edgecolor="#222", linewidth=0.7, label="End-to-End (IPC+JSON)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(engines)
    ax1.set_title("Simulation Wall-Clock Time (Kernel vs E2E)")
    ax1.set_ylabel("Wall Time (ms)")
    ax1.set_ylim(0, max(max(e2e_ms, default=1.0), max(kernel_ms, default=1.0)) * 1.22)
    for b in list(b1) + list(b2):
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() * 1.02, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=7.5)
    ax1.legend(fontsize=8)

    bars2 = ax2.bar(engines, tps, color=colors[: len(engines)], edgecolor="#222", linewidth=0.7)
    ax2.set_title("Reported Throughput (AT vs LT vs Aligned SimPy)")
    ax2.set_ylabel("System Throughput (GB/s)")
    ax2.set_ylim(0, max(tps) * 1.18 if tps else 1.0)
    for b in bars2:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() * 1.03, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=8.5)

    fig.suptitle("Fig 1. SystemC AT vs Contention-Free LT vs Semantically-Aligned SimPy", fontweight="bold")
    fig.tight_layout()
    return _save_multi(fig, out_dir, "fig1_speed_accuracy_lt_at_simpy")


def plot_fig2_topology_comparison(
    topo_data: dict[str, dict[str, dict[str, float]]],
    out_dir: Path,
) -> list[Path]:
    """Fig 2: 3 Topologies across scenarios (Throughput & CPU P99 Latency)."""
    scenarios = list(topo_data.keys())
    topos = ["shared_bus", "hierarchical_bus", "crossbar"]
    labels = ["Shared Bus", "Hierarchical + BridgeSC", "Crossbar"]
    colors = ["#4e79a7", "#f28e2b", "#59a14f"]

    x = np.arange(len(scenarios))
    w = 0.25
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.0))
    for i, (tp_key, lbl) in enumerate(zip(topos, labels)):
        tp_vals = [topo_data[s][tp_key]["throughput_gbps"] for s in scenarios]
        lat_vals = [topo_data[s][tp_key]["cpu_p99_ns"] for s in scenarios]
        ax1.bar(x + (i - 1) * w, tp_vals, width=w, label=lbl, color=colors[i], edgecolor="#222", linewidth=0.6)
        ax2.bar(x + (i - 1) * w, lat_vals, width=w, label=lbl, color=colors[i], edgecolor="#222", linewidth=0.6)

    ax1.set_xticks(x)
    ax1.set_xticklabels(scenarios, rotation=12, ha="right")
    ax1.set_ylabel("System Throughput (GB/s)")
    ax1.set_title("System Throughput by Topology")
    ax1.legend()

    ax2.set_xticks(x)
    ax2.set_xticklabels(scenarios, rotation=12, ha="right")
    ax2.set_ylabel("CPU P99 Tail Latency (ns)")
    ax2.set_title("CPU Control-Plane P99 Tail Latency")
    ax2.legend()

    fig.suptitle("Fig 2. Interconnect Topology Comparison Across Heterogeneous Workloads", fontweight="bold")
    fig.tight_layout()
    return _save_multi(fig, out_dir, "fig2_topology_comparison")


def plot_fig3_arbiter_fairness_latency(
    arb_data: dict[str, dict[str, float]],
    out_dir: Path,
) -> list[Path]:
    """Fig 3: 6 Arbiters Jain's Fairness Index vs CPU P99 Tail Latency."""
    arbs = list(arb_data.keys())
    jains = [arb_data[a]["jains_fairness"] for a in arbs]
    p99s = [arb_data[a]["cpu_p99_ns"] for a in arbs]
    colors = ["#e15759", "#4e79a7", "#76b7b2", "#59a14f", "#edc948", "#b07aa1"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.8, 3.8))
    ax1.bar(arbs, jains, color=colors[: len(arbs)], edgecolor="#222", linewidth=0.6)
    ax1.set_ylim(0, 1.12)
    ax1.set_ylabel("Jain's Fairness Index")
    ax1.set_title("Bandwidth Fairness Under Variable Bursts")
    for idx, val in enumerate(jains):
        ax1.text(idx, val + 0.02, f"{val:.3f}", ha="center", va="bottom", fontsize=8)

    ax2.scatter(jains, p99s, s=110, c=colors[: len(arbs)], edgecolors="#111", zorder=5)
    offsets = {
        "FP": (8, 4),
        "RR": (8, 8),
        "DRR": (8, -14),
        "TDMA": (-36, -14),
        "AXI4_QOS": (-54, -14),
        "WRR": (-34, 8),
    }
    for a, jv, lv in zip(arbs, jains, p99s):
        dx, dy = offsets.get(a, (6, 4))
        ax2.annotate(a, (jv, lv), textcoords="offset points", xytext=(dx, dy), fontsize=8.5, fontweight="bold")
    ax2.margins(x=0.18, y=0.18)
    ax2.set_xlabel("Jain's Fairness Index (Higher = Fairer)")
    ax2.set_ylabel("CPU P99 Tail Latency (ns) (Lower = Better)")
    ax2.set_title("Fairness vs Tail-Latency Trade-off")

    fig.suptitle("Fig 3. Six Pluggable Arbiters: Fairness & Tail-Latency Trade-off", fontweight="bold")
    fig.tight_layout()
    return _save_multi(fig, out_dir, "fig3_arbiter_fairness_latency")


def plot_fig4_cim_tiling_cliff(
    cim_sweep: list[dict[str, float]],
    out_dir: Path,
) -> list[Path]:
    """Fig 4: Capacity-Constrained CIM Off-Chip Weight Reloading Traffic Cliff."""
    caps_kb = [r["cim_capacity_kb"] for r in cim_sweep]
    tiles = [r["total_tiles"] for r in cim_sweep]
    reload_ratio = [r["weight_reload_ratio"] * 100.0 for r in cim_sweep]
    tps = [r["throughput_gbps"] for r in cim_sweep]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.8, 3.8))
    ax1.plot(caps_kb, tiles, marker="o", color="#e15759", linewidth=2, label="Off-Chip Weight Tiles")
    ax1.set_xscale("log", base=2)
    ax1.set_xlabel("On-Chip CIM Weight Capacity (KB)")
    ax1.set_ylabel("Total Weight Reload Tiles")
    ax1.set_title("CIM Capacity Overflow -> Weight Tiling Count")
    ax1.legend()

    ax2.plot(caps_kb, reload_ratio, marker="s", color="#4e79a7", linewidth=2, label="Weight Reload Traffic (%)")
    ax2_r = ax2.twinx()
    ax2_r.plot(caps_kb, tps, marker="^", color="#59a14f", linestyle="--", linewidth=2, label="System Throughput (GB/s)")
    ax2.set_xscale("log", base=2)
    ax2.set_xlabel("On-Chip CIM Weight Capacity (KB)")
    ax2.set_ylabel("Weight Reload Share (%)", color="#4e79a7")
    ax2_r.set_ylabel("System Throughput (GB/s)", color="#59a14f")
    ax2.set_title("Bus Traffic Share & Throughput vs CIM Capacity")
    lines1, lbl1 = ax2.get_legend_handles_labels()
    lines2, lbl2 = ax2_r.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, lbl1 + lbl2, loc="lower right")

    fig.suptitle("Fig 4. Capacity-Constrained CIM Weight-Stationary Tiling Effect (Edge-LLM Decode)", fontweight="bold")
    fig.tight_layout()
    return _save_multi(fig, out_dir, "fig4_cim_weight_tiling_cliff")


def plot_fig5_crossover_phase_diagram(
    cells: list[PhaseCell],
    out_dir: Path,
) -> list[Path]:
    """Fig 5: 2D Bandwidth / Compute / Memory / Outstanding-Latency Crossover Phase Diagram."""
    widths = sorted({c.bus_width_bits for c in cells})
    scales = sorted({c.compute_scale for c in cells})
    regime_code = {
        "Bandwidth-Bound": 0,
        "Compute-Bound": 1,
        "Outstanding-Latency-Bound": 2,
        "Memory-Bound": 3,
    }
    regime_tag = {0: "BW", 1: "CMP", 2: "OST", 3: "MEM"}

    grid_reg = np.zeros((len(scales), len(widths)))
    grid_tp = np.zeros((len(scales), len(widths)))
    for c in cells:
        r = scales.index(c.compute_scale)
        col = widths.index(c.bus_width_bits)
        grid_reg[r, col] = regime_code.get(c.regime, 0)
        grid_tp[r, col] = c.throughput_gbps

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.2))
    cmap = matplotlib.colors.ListedColormap(["#f28e2b", "#4e79a7", "#e15759", "#59a14f"])
    ax1.imshow(grid_reg, origin="lower", cmap=cmap, vmin=0, vmax=3, aspect="auto")
    ax1.set_xticks(range(len(widths)))
    ax1.set_xticklabels([str(w) for w in widths])
    ax1.set_yticks(range(len(scales)))
    ax1.set_yticklabels([f"{s:g}x" for s in scales])
    ax1.set_xlabel("Bus Width (bits)")
    ax1.set_ylabel("Accelerator Compute Scale")
    ax1.set_title("Bottleneck Regime Phase Map\n(Orange=BW, Blue=Compute, Red=OST, Green=MEM)")
    for r in range(len(scales)):
        for col in range(len(widths)):
            tag = regime_tag[int(grid_reg[r, col])]
            ax1.text(col, r, f"{tag}\n{grid_tp[r, col]:.1f}", ha="center", va="center", color="white", fontsize=7.5, fontweight="bold")

    im2 = ax2.imshow(grid_tp, origin="lower", cmap="viridis", aspect="auto")
    ax2.set_xticks(range(len(widths)))
    ax2.set_xticklabels([str(w) for w in widths])
    ax2.set_yticks(range(len(scales)))
    ax2.set_yticklabels([f"{s:g}x" for s in scales])
    ax2.set_xlabel("Bus Width (bits)")
    ax2.set_ylabel("Accelerator Compute Scale")
    ax2.set_title("System Throughput Contour (GB/s)")
    fig.colorbar(im2, ax=ax2, label="Throughput (GB/s)")

    fig.suptitle("Fig 5. Dynamic Bandwidth / Compute / Memory / Outstanding Crossover Phase Diagram", fontweight="bold")
    fig.tight_layout()
    return _save_multi(fig, out_dir, "fig5_crossover_phase_diagram")


def plot_fig6_four_quadrant(
    quad_data: dict[str, dict[str, float]],
    out_dir: Path,
) -> list[Path]:
    """Fig 6: Six-State Orthogonal Wall-Clock Time Attribution Stacked Bar Chart."""
    configs = list(quad_data.keys())
    has_six = any("rho_memory" in quad_data[k] and (quad_data[k].get("rho_memory", 0.0) > 0 or quad_data[k].get("rho_bus_xfer", 0.0) > 0) for k in configs)

    fig, ax = plt.subplots(figsize=(9.2, 4.2))
    x = np.arange(len(configs))
    if has_six:
        c_vals = np.array([quad_data[k]["rho_compute"] * 100.0 for k in configs])
        bx_vals = np.array([quad_data[k].get("rho_bus_xfer", 0.0) * 100.0 for k in configs])
        mem_vals = np.array([quad_data[k].get("rho_memory", 0.0) * 100.0 for k in configs])
        aw_vals = np.array([quad_data[k].get("rho_arb_wait", 0.0) * 100.0 for k in configs])
        rw_vals = np.array([quad_data[k].get("rho_resp_wait", 0.0) * 100.0 for k in configs])
        os_vals = np.array([quad_data[k]["rho_outstanding_stall"] * 100.0 for k in configs])

        b = np.zeros(len(configs))
        for vals, lbl, col in [
            (c_vals, "Compute", "#4e79a7"),
            (bx_vals, "Bus Transfer", "#59a14f"),
            (mem_vals, "Memory (Queue+Access)", "#76b7b2"),
            (aw_vals, "Arb Wait", "#f28e2b"),
            (rw_vals, "Resp Wait", "#edc948"),
            (os_vals, "Outstanding Stall", "#e15759"),
        ]:
            ax.bar(x, vals, bottom=b, label=lbl, color=col)
            b = b + vals
        ax.set_title("Fig 6. Six-State Orthogonal Active-Window Time Attribution", fontweight="bold")
        ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.22))
    else:
        c_vals = np.array([quad_data[k]["rho_compute"] * 100.0 for k in configs])
        t_vals = np.array([quad_data[k]["rho_transfer"] * 100.0 for k in configs])
        ct_vals = np.array([quad_data[k]["rho_contention"] * 100.0 for k in configs])
        os_vals = np.array([quad_data[k]["rho_outstanding_stall"] * 100.0 for k in configs])
        ax.bar(x, c_vals, label="Compute", color="#4e79a7")
        ax.bar(x, t_vals, bottom=c_vals, label="Data Transfer", color="#59a14f")
        ax.bar(x, ct_vals, bottom=c_vals + t_vals, label="Bus Contention", color="#f28e2b")
        ax.bar(x, os_vals, bottom=c_vals + t_vals + ct_vals, label="Outstanding Stall", color="#e15759")
        ax.set_title("Fig 6. Orthogonal Active-Window Time Attribution", fontweight="bold")
        ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.22))

    ax.set_xticks(x)
    ax.set_xticklabels(configs, rotation=14, ha="right")
    ax.set_ylabel("Active Window Share (%)")
    ax.set_ylim(0, 108)
    fig.tight_layout()
    return _save_multi(fig, out_dir, "fig6_four_quadrant_attribution")


def plot_fig7_pareto_topsis(
    campaign: CampaignSummary,
    out_dir: Path,
) -> list[Path]:
    """Fig 7: Multi-Objective Pareto Frontier (Throughput vs Normalized Cost vs CPU P99) + TOPSIS Knee."""
    all_pts = [r for recs in campaign.all_records.values() for r in recs if r.feasible and not r.pruned_by_f0]
    pf = sorted(campaign.pareto_records, key=lambda r: r.normalized_cost)

    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    ax.scatter(
        [r.normalized_cost for r in all_pts],
        [r.throughput_gbps for r in all_pts],
        c="#cccccc",
        alpha=0.45,
        s=24,
        label="Explored Designs",
    )
    sc = ax.scatter(
        [r.normalized_cost for r in pf],
        [r.throughput_gbps for r in pf],
        c=[r.cpu_p99_ns for r in pf],
        cmap="plasma_r",
        s=75,
        edgecolors="#111",
        linewidth=0.8,
        zorder=5,
        label="Pareto-Optimal Front",
    )
    ax.plot(
        [r.normalized_cost for r in pf],
        [r.throughput_gbps for r in pf],
        color="#222222",
        linestyle="--",
        linewidth=1.1,
        alpha=0.7,
    )
    if campaign.knee_point is not None:
        kp = campaign.knee_point
        ax.scatter(
            [kp.normalized_cost],
            [kp.throughput_gbps],
            marker="*",
            s=280,
            c="#d62728",
            edgecolors="#111",
            zorder=8,
            label=(
                f"TOPSIS Knee ({kp.design.topology}, {kp.design.arbiter}, "
                f"{kp.design.bus_width_bits}b@{kp.design.bus_freq_mhz:.0f}MHz)"
            ),
        )

    fig.colorbar(sc, ax=ax, label="CPU P99 Tail Latency (ns)")
    ax.set_xlabel("Normalized Hardware Cost Proxy (Uncalibrated Dimensionless)")
    ax.set_ylabel("System Throughput (GB/s)")
    ax.set_title("Fig 7. Multi-Objective DSE Pareto Frontier & TOPSIS Knee-Point", fontweight="bold")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    return _save_multi(fig, out_dir, "fig7_pareto_frontier_topsis")


ALGO_PALETTE: dict[str, str] = {
    "LLM-Trace-Hybrid": "#d62728",
    "Rule-Trace-Hybrid": "#8c564b",
    "BoTorch-qNEHVI": "#1f77b4",
    "MOTPE": "#2ca02c",
    "NSGA-II": "#ff7f0e",
    "BlackBox-1Opt": "#9467bd",
    "BlackBox-LLM": "#9467bd",
    "Sobol": "#7f7f7f",
}


def plot_fig8_hv_convergence(
    campaign: CampaignSummary,
    out_dir: Path,
) -> list[Path]:
    """Fig 8: Multi-Seed Hypervolume Convergence Shaded-Band Comparison + Holm/MWU p-values."""
    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    x = np.arange(1, campaign.budget + 1)
    for algo in campaign.algorithms:
        mat = np.array(campaign.hv_curves[algo], dtype=np.float64)
        mean = mat.mean(axis=0)
        std = mat.std(axis=0)
        col = ALGO_PALETTE.get(algo, "#333333")
        lw = 2.4 if algo == "LLM-Trace-Hybrid" else 1.6
        p_txt = ""
        if algo in campaign.p_values_vs_hybrid:
            p_txt = f" (p={campaign.p_values_vs_hybrid[algo]:.3f})"
        ax.plot(x, mean, label=f"{algo}: HV={mean[-1]:.3f}±{std[-1]:.3f}{p_txt}", color=col, linewidth=lw)
        ax.fill_between(x, mean - std, mean + std, color=col, alpha=0.14)

    ax.set_xlabel("SystemC AT Evaluation Budget (N)")
    ax.set_ylabel("3D Normalized Hypervolume (Union-Frozen, Higher is Better)")
    ax.set_title(
        f"Fig 8. Multi-Seed ({len(campaign.seeds)} Seeds) Hypervolume Convergence & Ablation",
        fontweight="bold",
    )
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    return _save_multi(fig, out_dir, "fig8_hv_convergence_ablation")


def plot_fig8_dual_workload_ablation(
    llm_res: dict[str, Any],
    vis_res: dict[str, Any],
    out_dir: Path,
    algorithms: list[str] | None = None,
) -> list[Path]:
    """Fig 8 (Dual-Panel): Multi-seed dual-workload 7-algorithm HV convergence & ablation."""
    algos = algorithms or list(llm_res.get("hv_curves", {}).keys())
    n_seeds = len(llm_res["seeds"])
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.4), dpi=300, sharey=False)
    for ax, res, title in [
        (axes[0], llm_res, f"(a) Edge-LLM Decode (TinyLlama Full, {n_seeds} Seeds)"),
        (axes[1], vis_res, f"(b) Edge-Vision CNN (ResNet-18 Full, {n_seeds} Seeds)"),
    ]:
        xs = np.arange(1, res["budget"] + 1)
        for algo in algos:
            mat = np.array(res["hv_curves"][algo], dtype=float)
            mean = mat.mean(axis=0)
            std = mat.std(axis=0)
            c = ALGO_PALETTE.get(algo, "#333333")
            lw = 2.6 if algo == "LLM-Trace-Hybrid" else 1.5
            ls = "--" if algo in ("Rule-Trace-Hybrid", "BlackBox-LLM") else "-"
            p_str = ""
            if algo != "LLM-Trace-Hybrid":
                pv = res["holm_adjusted_p_values"][algo]
                p_str = f" (p_holm={pv:.3f})"
            label = f"{algo}: {mean[-1]:.3f}±{std[-1]:.3f}{p_str}"
            ax.plot(xs, mean, color=c, lw=lw, ls=ls, label=label)
            ax.fill_between(xs, np.maximum(0.0, mean - std), mean + std, color=c, alpha=0.10)

        ax.set_title(title, fontweight="bold", fontsize=10.5)
        ax.set_xlabel("SystemC AT Evaluation Budget (N)")
        ax.set_ylabel("3D Normalized Hypervolume (Union-Frozen, Higher is Better)")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="lower right", fontsize=7.5, framealpha=0.92)

    fig.suptitle(
        f"Fig 8. Dual-Workload Multi-Seed ({n_seeds} Seeds) 7-Algorithm DSE Convergence & Ablation",
        fontweight="bold",
        fontsize=12,
        y=0.99,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    return _save_multi(fig, out_dir, "fig8_hv_convergence_ablation")


def write_html_audit_dashboard(
    out_html: Path,
    figures_dir: Path,
    summary_stats: dict[str, Any],
    embed_base64: bool = False,
) -> Path:
    """Generate a static HTML dashboard embedding figures, waveforms, and dual-workload DSE tables."""
    return build_audit_dashboard_html(
        out_html=out_html,
        figures_dir=figures_dir,
        summary_stats=summary_stats,
        embed_base64=embed_base64,
        results_dir=figures_dir.parent,
    )
