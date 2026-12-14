"""Publication-grade 8-figure generator (300 DPI PNG/PDF/SVG) + HTML/Markdown audit report."""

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
    """Fig 1: SystemC AT vs SystemC LT vs Minimal SimPy simulation rate & accuracy."""
    engines = list(bench_data.keys())
    wall_ms = [bench_data[e]["wall_time_ms"] for e in engines]
    tps = [bench_data[e]["throughput_gbps"] for e in engines]
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.8))
    bars1 = ax1.bar(engines, wall_ms, color=colors[: len(engines)], edgecolor="#222", linewidth=0.7)
    ax1.set_title("Simulation Wall-Clock Time (Lower is Faster)")
    ax1.set_ylabel("Wall Time (ms)")
    ax1.set_ylim(0, max(wall_ms) * 1.18 if wall_ms else 1.0)
    for b in bars1:
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() * 1.03, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=8.5)

    bars2 = ax2.bar(engines, tps, color=colors[: len(engines)], edgecolor="#222", linewidth=0.7)
    ax2.set_title("Reported Throughput (Pipelined AT vs Blocking LT/SimPy)")
    ax2.set_ylabel("System Throughput (GB/s)")
    ax2.set_ylim(0, max(tps) * 1.18 if tps else 1.0)
    for b in bars2:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() * 1.03, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=8.5)

    fig.suptitle("Fig 1. Authoritative SystemC AT vs Contention-Free LT vs Python SimPy Baseline", fontweight="bold")
    fig.tight_layout()
    return _save_multi(fig, out_dir, "fig1_speed_accuracy_lt_at_simpy")


def plot_fig2_topology_comparison(
    topo_data: dict[str, dict[str, dict[str, float]]],
    out_dir: Path,
) -> list[Path]:
    """Fig 2: 3 Topologies across scenarios (Throughput & CPU P99 Latency)."""
    scenarios = list(topo_data.keys())
    topos = ["shared_bus", "hierarchical_bus", "crossbar"]
    labels = ["Shared Bus", "Hierarchical + Bridge", "Crossbar"]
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
    """Fig 5: 2D Bandwidth / Compute / Outstanding-Latency Crossover Phase Diagram."""
    widths = sorted({c.bus_width_bits for c in cells})
    scales = sorted({c.compute_scale for c in cells})
    regime_code = {"Bandwidth-Bound": 0, "Compute-Bound": 1, "Outstanding-Latency-Bound": 2}

    grid_reg = np.zeros((len(scales), len(widths)))
    grid_tp = np.zeros((len(scales), len(widths)))
    for c in cells:
        r = scales.index(c.compute_scale)
        col = widths.index(c.bus_width_bits)
        grid_reg[r, col] = regime_code.get(c.regime, 0)
        grid_tp[r, col] = c.throughput_gbps

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.2))
    cmap = matplotlib.colors.ListedColormap(["#f28e2b", "#4e79a7", "#e15759"])
    ax1.imshow(grid_reg, origin="lower", cmap=cmap, vmin=0, vmax=2, aspect="auto")
    ax1.set_xticks(range(len(widths)))
    ax1.set_xticklabels([str(w) for w in widths])
    ax1.set_yticks(range(len(scales)))
    ax1.set_yticklabels([f"{s:g}x" for s in scales])
    ax1.set_xlabel("Bus Width (bits)")
    ax1.set_ylabel("Accelerator Compute Scale")
    ax1.set_title("Bottleneck Regime Phase Map\n(Orange=BW, Blue=Compute, Red=Outstanding)")
    for r in range(len(scales)):
        for col in range(len(widths)):
            tag = ["BW", "CMP", "OST"][int(grid_reg[r, col])]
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

    fig.suptitle("Fig 5. Dynamic Bandwidth / Compute / Outstanding-Latency Crossover Phase Diagram", fontweight="bold")
    fig.tight_layout()
    return _save_multi(fig, out_dir, "fig5_crossover_phase_diagram")


def plot_fig6_four_quadrant(
    quad_data: dict[str, dict[str, float]],
    out_dir: Path,
) -> list[Path]:
    """Fig 6: 4-Quadrant Orthogonal Time Attribution Stacked Bar Chart."""
    configs = list(quad_data.keys())
    c_vals = np.array([quad_data[k]["rho_compute"] * 100.0 for k in configs])
    t_vals = np.array([quad_data[k]["rho_transfer"] * 100.0 for k in configs])
    ct_vals = np.array([quad_data[k]["rho_contention"] * 100.0 for k in configs])
    os_vals = np.array([quad_data[k]["rho_outstanding_stall"] * 100.0 for k in configs])

    fig, ax = plt.subplots(figsize=(8.6, 4.0))
    x = np.arange(len(configs))
    ax.bar(x, c_vals, label="Compute", color="#4e79a7")
    ax.bar(x, t_vals, bottom=c_vals, label="Data Transfer", color="#59a14f")
    ax.bar(x, ct_vals, bottom=c_vals + t_vals, label="Bus Contention", color="#f28e2b")
    ax.bar(x, os_vals, bottom=c_vals + t_vals + ct_vals, label="Outstanding Stall", color="#e15759")
    ax.set_xticks(x)
    ax.set_xticklabels(configs, rotation=14, ha="right")
    ax.set_ylabel("Active Time Share (%)")
    ax.set_ylim(0, 108)
    ax.set_title("Fig 6. Four-Quadrant Orthogonal Time Attribution Across Configurations", fontweight="bold")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.22))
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
    ax.set_xlabel("Normalized Hardware Cost Proxy (Dimensionless)")
    ax.set_ylabel("System Throughput (GB/s)")
    ax.set_title("Fig 7. Multi-Objective DSE Pareto Frontier & TOPSIS Knee-Point", fontweight="bold")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    return _save_multi(fig, out_dir, "fig7_pareto_frontier_topsis")


def plot_fig8_hv_convergence(
    campaign: CampaignSummary,
    out_dir: Path,
) -> list[Path]:
    """Fig 8: 5-Seed Hypervolume Convergence Shaded-Band Comparison + Wilcoxon p-values."""
    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    palette = {
        "LLM-Trace-WarmStart": "#d62728",
        "Trace-Rule-Hybrid": "#d62728",
        "Trace-Hybrid-DSE": "#d62728",
        "BoTorch-qNEHVI": "#1f77b4",
        "MOTPE": "#2ca02c",
        "NSGA-II": "#ff7f0e",
        "BlackBox-1Opt": "#9467bd",
        "BlackBox-LLM": "#9467bd",
        "Sobol": "#7f7f7f",
    }
    x = np.arange(1, campaign.budget + 1)
    for algo in campaign.algorithms:
        mat = np.array(campaign.hv_curves[algo], dtype=np.float64)
        mean = mat.mean(axis=0)
        std = mat.std(axis=0)
        col = palette.get(algo, "#333333")
        lw = 2.4 if algo in ("Trace-Rule-Hybrid", "LLM-Trace-WarmStart", "Trace-Hybrid-DSE") else 1.6
        p_txt = ""
        if algo in campaign.p_values_vs_hybrid:
            p_txt = f" (p={campaign.p_values_vs_hybrid[algo]:.3f})"
        ax.plot(x, mean, label=f"{algo}: HV={mean[-1]:.3f}±{std[-1]:.3f}{p_txt}", color=col, linewidth=lw)
        ax.fill_between(x, mean - std, mean + std, color=col, alpha=0.14)

    ax.set_xlabel("SystemC AT Evaluation Budget (N)")
    ax.set_ylabel("3D Normalized Hypervolume (Higher is Better)")
    ax.set_title(
        f"Fig 8. Multi-Seed ({len(campaign.seeds)} Seeds) Hypervolume Convergence & Ablation",
        fontweight="bold",
    )
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    return _save_multi(fig, out_dir, "fig8_hv_convergence_ablation")


def write_html_audit_dashboard(
    out_html: Path,
    figures_dir: Path,
    summary_stats: dict[str, Any],
    embed_base64: bool = False,
) -> Path:
    """Generate a polished static HTML dashboard embedding figures, waveforms, and dual-workload DSE tables."""
    return build_audit_dashboard_html(
        out_html=out_html,
        figures_dir=figures_dir,
        summary_stats=summary_stats,
        embed_base64=embed_base64,
        results_dir=figures_dir.parent,
    )
