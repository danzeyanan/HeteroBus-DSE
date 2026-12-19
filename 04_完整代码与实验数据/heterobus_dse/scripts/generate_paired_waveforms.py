"""Generate 3 Paired Causal Timing Waveform Figures directly from SystemC AT Perfetto JSON & VCD outputs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from heterobus.engine_client.systemc_pool import PersistentSystemCPool
from heterobus.schemas import ArchitectureSpec, SimulationOptions, SimulationRequest, WorkloadSpec


def _parse_perfetto_events(trace_path: Path) -> list[dict[str, Any]]:
    raw = json.loads(trace_path.read_text(encoding="utf-8"))
    events = raw.get("traceEvents", raw) if isinstance(raw, dict) else raw
    out: list[dict[str, Any]] = []
    for ev in events:
        if ev.get("ph") == "X" and "ts" in ev and "dur" in ev:
            out.append(
                {
                    "name": str(ev.get("name", "")),
                    "cat": str(ev.get("cat", "")),
                    "ts_ns": float(ev["ts"]) * 1000.0,  # Perfetto us -> ns
                    "dur_ns": float(ev["dur"]) * 1000.0,
                    "tid": str(ev.get("tid", "")),
                    "args": ev.get("args", {}),
                }
            )
    return out


def _resolve_master_key(ev: dict[str, Any]) -> str | None:
    fields = (
        str(ev["name"]).lower(),
        str(ev["cat"]).lower(),
        str(ev["tid"]).lower(),
        str(ev["args"].get("master", "")).lower(),
    )
    for m in ("CPU", "VPU", "CIM"):
        token = m.lower()
        if any(token in f for f in fields):
            return m
    return None


def _plot_gantt_panel(
    ax: plt.Axes,
    events: list[dict[str, Any]],
    title: str,
    t_max_ns: float,
) -> None:
    colors = {"CPU": "#d62728", "VPU": "#1f77b4", "CIM": "#2ca02c"}
    y_map = {"CPU": 2, "VPU": 1, "CIM": 0}

    for ev in events:
        if ev["ts_ns"] > t_max_ns:
            continue
        m_key = _resolve_master_key(ev)
        if m_key is None:
            continue
        dur = min(ev["dur_ns"], t_max_ns - ev["ts_ns"])
        if dur <= 0:
            continue
        alpha = 0.85 if "RESP" not in ev["name"] else 0.45
        ax.barh(
            y_map[m_key],
            dur,
            left=ev["ts_ns"],
            height=0.58,
            color=colors[m_key],
            edgecolor="#1a1a1a",
            linewidth=0.45,
            alpha=alpha,
        )

    ax.set_yticks([0, 1, 2])
    ax.set_yticklabels(["CIM -> DRAM", "VPU -> DRAM", "CPU -> SRAM"], fontweight="bold")
    ax.set_xlim(0, t_max_ns)
    ax.set_xlabel("Simulation Time (ns)")
    ax.set_title(title, fontweight="bold", fontsize=10.5)
    ax.grid(True, axis="x", alpha=0.3)


def _parse_vcd(vcd_path: Path) -> tuple[dict[str, str], dict[str, list[tuple[float, int]]]]:
    id_to_name: dict[str, str] = {}
    series: dict[str, list[tuple[float, int]]] = {}
    cur_t_ns = 0.0
    in_defs = True
    for line in vcd_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = line.strip()
        if not s:
            continue
        if in_defs:
            if s.startswith("$var"):
                parts = s.split()
                if len(parts) >= 5:
                    vid = parts[3]
                    vname = parts[4]
                    id_to_name[vid] = vname
                    series[vname] = []
            elif s.startswith("$enddefinitions"):
                in_defs = False
            continue
        if s.startswith("#"):
            cur_t_ns = float(s[1:]) / 1000.0  # ps -> ns
        elif s[0] in ("0", "1"):
            val = int(s[0])
            vid = s[1:].strip()
            if vid in id_to_name:
                series[id_to_name[vid]].append((cur_t_ns, val))
        elif s[0] in ("b", "B"):
            parts = s[1:].split()
            if len(parts) == 2 and parts[1] in id_to_name:
                try:
                    val = int(parts[0].replace("x", "0").replace("z", "0"), 2)
                except ValueError:
                    val = 0
                series[id_to_name[parts[1]]].append((cur_t_ns, val))
    return id_to_name, series


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    traces_dir = root / "results" / "traces"
    shots_dir = root / "results" / "screenshots"
    traces_dir.mkdir(parents=True, exist_ok=True)
    shots_dir.mkdir(parents=True, exist_ok=True)

    raw_rt = yaml.safe_load((root / "configs" / "templates" / "04_realtime_mixed_criticality" / "template.yaml").read_text(encoding="utf-8"))
    arch_rt = ArchitectureSpec.model_validate(raw_rt["architecture"])
    wl_rt = WorkloadSpec.model_validate(raw_rt["workload"])

    with PersistentSystemCPool(num_workers=2) as pool:
        # Pair 1: Shared Bus vs Crossbar (same workload, same window)
        a_sh = arch_rt.model_copy(deep=True)
        a_sh.topology = "shared_bus"
        a_sh.arbiter = "RR"
        p_sh = traces_dir / "pair1_shared_bus.trace.json"
        v_sh = traces_dir / "pair1_shared_bus.vcd"
        r_sh = pool.run(
            SimulationRequest(
                architecture=a_sh,
                workload=wl_rt,
                options=SimulationOptions(trace_json_path=str(p_sh), vcd_path=str(v_sh)),
            )
        )

        a_xb = arch_rt.model_copy(deep=True)
        a_xb.topology = "crossbar"
        a_xb.arbiter = "RR"
        p_xb = traces_dir / "pair1_crossbar.trace.json"
        r_xb = pool.run(
            SimulationRequest(
                architecture=a_xb,
                workload=wl_rt,
                options=SimulationOptions(trace_json_path=str(p_xb)),
            )
        )

        # Pair 2: max_outstanding=1 vs max_outstanding=8 (same workload, same window)
        a_m1 = arch_rt.model_copy(deep=True)
        a_m1.topology = "crossbar"
        for m in a_m1.masters:
            m.max_outstanding = 1
        p_m1 = traces_dir / "pair2_out_m1.trace.json"
        r_m1 = pool.run(
            SimulationRequest(
                architecture=a_m1,
                workload=wl_rt,
                options=SimulationOptions(trace_json_path=str(p_m1)),
            )
        )

        a_m8 = arch_rt.model_copy(deep=True)
        a_m8.topology = "crossbar"
        for m in a_m8.masters:
            m.max_outstanding = 8
        p_m8 = traces_dir / "pair2_out_m8.trace.json"
        r_m8 = pool.run(
            SimulationRequest(
                architecture=a_m8,
                workload=wl_rt,
                options=SimulationOptions(trace_json_path=str(p_m8)),
            )
        )
    for label, res in (("pair1_shared", r_sh), ("pair1_xbar", r_xb), ("pair2_m1", r_m1), ("pair2_m8", r_m8)):
        if res.status != "ok":
            raise RuntimeError(f"Waveform simulation '{label}' failed: {res.status} {res.error_message}")

    # Render Pair 1
    ev_sh = _parse_perfetto_events(p_sh)
    ev_xb = _parse_perfetto_events(p_xb)
    t_win1 = 600.0
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.5, 5.8), dpi=300, sharex=True)
    _plot_gantt_panel(
        ax1,
        ev_sh,
        f"(a) Shared Bus (Serial Queuing Contention) — CPU P99 = {r_sh.masters['CPU'].p99_latency_ns:.1f} ns",
        t_win1,
    )
    _plot_gantt_panel(
        ax2,
        ev_xb,
        f"(b) Crossbar (Disjoint Master-Slave True Vertical Overlap) — CPU P99 = {r_xb.masters['CPU'].p99_latency_ns:.1f} ns",
        t_win1,
    )
    fig.suptitle(
        "Paired Perfetto Timing Evidence 1: Shared Bus vs Crossbar (Identical Workload & 0–600 ns Window)",
        fontweight="bold",
        fontsize=11.5,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(shots_dir / "pair1_topology_shared_vs_crossbar.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Render Pair 2
    ev_m1 = _parse_perfetto_events(p_m1)
    ev_m8 = _parse_perfetto_events(p_m8)
    t_win2 = 800.0
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.5, 5.8), dpi=300, sharex=True)
    _plot_gantt_panel(
        ax1,
        ev_m1,
        f"(a) max_outstanding = 1 (Pipeline Stall Gaps) — Throughput = {r_m1.system_throughput_gbps:.2f} GB/s",
        t_win2,
    )
    _plot_gantt_panel(
        ax2,
        ev_m8,
        f"(b) max_outstanding = 8 (Full Pipeline Saturation) — Throughput = {r_m8.system_throughput_gbps:.2f} GB/s",
        t_win2,
    )
    fig.suptitle(
        "Paired Perfetto Timing Evidence 2: Outstanding Depth M=1 vs M=8 (Identical Workload & 0–800 ns Window)",
        fontweight="bold",
        fontsize=11.5,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(shots_dir / "pair2_outstanding_m1_vs_m8.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Render Pair 3: VCD signal transitions
    _, vcd_series = _parse_vcd(v_sh)
    sig_names = list(vcd_series.keys())[:4]
    if not sig_names:
        raise RuntimeError(f"No VCD signals parsed from {v_sh}")
    fig, axes = plt.subplots(max(2, len(sig_names)), 1, figsize=(11.5, 5.2), dpi=300, sharex=True)
    if not isinstance(axes, np.ndarray):
        axes = np.array([axes])
    t_vcd_max = 600.0
    palette = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd"]
    for idx, name in enumerate(sig_names):
        pts = [(t, v) for t, v in vcd_series[name] if t <= t_vcd_max]
        if not pts:
            pts = [(0.0, 0), (t_vcd_max, 0)]
        else:
            pts.append((t_vcd_max, pts[-1][1]))
        ts = [p[0] for p in pts]
        vs = [p[1] for p in pts]
        axes[idx].step(ts, vs, where="post", color=palette[idx % len(palette)], lw=1.6)
        axes[idx].fill_between(ts, vs, step="post", color=palette[idx % len(palette)], alpha=0.15)
        axes[idx].set_ylabel(name, fontsize=9, fontweight="bold")
        axes[idx].grid(True, alpha=0.3)
    axes[-1].set_xlabel("Simulation Time (ns)")
    fig.suptitle(
        "Signal-Level VCD Waveform Evidence: SystemC AT Bus Arbitration & Pending Queue Transitions (0–600 ns)",
        fontweight="bold",
        fontsize=11.5,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(shots_dir / "pair3_vcd_signal_transitions.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(
        f"[Waveforms] Generated 3 paired causal waveform figures in {shots_dir}\n"
        f"  Pair1: SharedBus CPU P99={r_sh.masters['CPU'].p99_latency_ns:.2f}ns vs Crossbar={r_xb.masters['CPU'].p99_latency_ns:.2f}ns\n"
        f"  Pair2: M=1 TP={r_m1.system_throughput_gbps:.2f} GB/s vs M=8 TP={r_m8.system_throughput_gbps:.2f} GB/s\n"
        f"  Pair3: VCD signals={sig_names}"
    )


if __name__ == "__main__":
    main()
