"""Pure-stdlib HTML audit dashboard builder for HeteroBus-DSE (zero external dependencies)."""

from __future__ import annotations

import base64
import html
import json
from pathlib import Path
from typing import Any


def _load_json_if_exists(path: Path | None) -> dict[str, Any]:
    if path is None or not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _resolve_img_src(
    img_path: Path,
    rel_src: str,
    embed_base64: bool,
) -> str:
    if embed_base64 and img_path.exists():
        b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
        return f"data:image/png;base64,{b64}"
    return rel_src


def build_audit_dashboard_html(
    out_html: Path,
    figures_dir: Path,
    summary_stats: dict[str, Any] | None = None,
    embed_base64: bool = False,
    results_dir: Path | None = None,
) -> Path:
    """Build a polished, self-contained interactive HTML audit console using Python stdlib only."""
    out_html.parent.mkdir(parents=True, exist_ok=True)
    res_root = results_dir or figures_dir.parent

    audit_data = (
        dict(summary_stats)
        if summary_stats
        else _load_json_if_exists(res_root / "audit_summary.json")
    )
    dual_dse = _load_json_if_exists(res_root / "dse_dual_workload_summary.json")
    single_dse = _load_json_if_exists(res_root / "dse_campaign_summary.json")
    nl_bench = _load_json_if_exists(res_root / "nl2template_benchmark_report.json")

    fig_specs: list[tuple[str, str, str, str]] = [
        (
            "fig1_speed_accuracy_lt_at_simpy",
            "仿真引擎速度与精度权衡",
            "对比 QuickThreads Release 编译下 SystemC AT、无竞争 LT 与语义对齐 SimPy 的核内时间/端到端耗时及吞吐差异。",
            "sim",
        ),
        (
            "fig2_topology_comparison",
            "三类互连拓扑跨场景性能对比",
            "展示 Shared Bus、真实两级 BridgeSC 分层总线与 Crossbar 在三类异构负载下的系统吞吐与 CPU P99 尾延迟。",
            "sim",
        ),
        (
            "fig3_arbiter_fairness_latency",
            "六种可插拔仲裁器公平性与尾延迟权衡",
            "半双工互斥条件下对比 FP、RR、WRR、DRR、TDMA 与 AXI4_QOS 的 Jain 带宽公平性与 CPU P99 尾延迟。",
            "sim",
        ),
        (
            "fig4_cim_weight_tiling_cliff",
            "容量受限 CIM 权重驻留分块悬崖",
            "扫描片上 CIM 阵列容量（64 KB 至 2048 KB）对片外 DRAM 权重重载占比与系统吞吐的非线性影响。",
            "sim",
        ),
        (
            "fig5_crossover_phase_diagram",
            "带宽受限 / 计算受限 / 存储受限二维相变图",
            "在总线位宽与计算尺度二维网格上提取对角阶梯相变边界，识别带宽受限、计算受限、存储受限与并发受限相区。",
            "sim",
        ),
        (
            "fig6_four_quadrant_attribution",
            "六态正交挂钟时间归因",
            "基于扫描线区间并集严格保证挂钟时间守恒（六态之和 = 活动窗口），量化计算、总线传输、存储排队/访问、仲裁等待与并发停顿。",
            "sim",
        ),
        (
            "fig7_pareto_frontier_topsis",
            "三维多目标帕累托前沿与 TOPSIS 膝点",
            "在吞吐量、归一化硬件成本代理（未标定无量纲假设）与 CPU P99 尾延迟三维空间提取非支配前沿及均衡推荐膝点。",
            "dse",
        ),
        (
            "fig8_hv_convergence_ablation",
            "双负载多种子 7 算法 DSE 消融收敛曲线",
            "基于并集冻结归一化空间与 Holm 校正检验，对比真实 LLM-Trace-Hybrid、BlackBox-LLM、Rule-Trace-Hybrid、BoTorch-qNEHVI、MOTPE、NSGA-II 与 Sobol。",
            "dse",
        ),
    ]

    shot_specs: list[tuple[str, str, str]] = [
        (
            "pair1_topology_shared_vs_crossbar",
            "同窗对比 1：Shared Bus 串行争抢 vs Crossbar 垂直并行重叠",
            "相同工作负载与 0–600 ns 时间窗下由 Perfetto Trace 直接渲染的实测事务并行与争抢波形。",
        ),
        (
            "pair2_outstanding_m1_vs_m8",
            "同窗对比 2：Outstanding 深度 M=1 停顿 vs M=8 流水打满",
            "相同工作负载与 0–800 ns 时间窗下实测 Outstanding 并发深度对流水线掩盖内存延迟的影响。",
        ),
        (
            "pair3_vcd_signal_transitions",
            "信号级 VCD 协同观测：bus.active_master 与 pending_reqs",
            "由 SystemC 仿真同步导出的 VCD 信号跳变波形，可用于核查仲裁切换、队列排空与反压时序。",
        ),
    ]

    figures_payload: list[dict[str, str]] = []
    for stem, title, desc, group in fig_specs:
        png_path = figures_dir / f"{stem}.png"
        if png_path.exists():
            figures_payload.append(
                {
                    "id": stem,
                    "title": title,
                    "desc": desc,
                    "group": group,
                    "src": _resolve_img_src(png_path, f"figures/{stem}.png", embed_base64),
                }
            )

    shots_dir = res_root / "screenshots"
    shots_payload: list[dict[str, str]] = []
    for stem, title, desc in shot_specs:
        png_path = shots_dir / f"{stem}.png"
        if png_path.exists():
            shots_payload.append(
                {
                    "id": stem,
                    "title": title,
                    "desc": desc,
                    "group": "wave",
                    "src": _resolve_img_src(png_path, f"screenshots/{stem}.png", embed_base64),
                }
            )

    llm_block = dual_dse.get("edge_llm_decode") or single_dse
    vis_block = dual_dse.get("edge_vision_resnet18") or {}

    llm_hyb_hv = (
        llm_block.get("final_hv_stats", {}).get("LLM-Trace-Hybrid", {}).get("mean")
        if llm_block
        else None
    )
    llm_bb_hv = (
        llm_block.get("final_hv_stats", {}).get("BlackBox-LLM", {}).get("mean")
        if llm_block
        else None
    )
    llm_p_bb = (
        llm_block.get("holm_adjusted_p_values", {}).get("BlackBox-LLM")
        if llm_block
        else None
    )
    speed_txt = str(
        audit_data.get(
            "SystemC AT (QuickThreads) vs Aligned SimPy Speedup (ResNet-18)",
            audit_data.get("SystemC AT (QuickThreads) vs SimPy Speedup (ResNet-18)", "N/A"),
        )
    )
    parity_txt = str(
        audit_data.get(
            "Tri-Party 0-ps Parity (SystemC AT vs Analytical vs SimPy)",
            "N/A",
        )
    )
    nl_pass1 = nl_bench.get("pass_at_1_rate")
    nl_pass3 = nl_bench.get("pass_at_3_rate")
    nl_total = nl_bench.get("total_cases", 50)
    nl_models = ", ".join(nl_bench.get("api_models_seen", [])) or "N/A"

    kpis = [
        (
            "三方零误差一致性",
            "0 ps 偏差" if "PASS" in parity_txt else "CHECK",
            parity_txt,
        ),
        (
            "QuickThreads 仿真加速比",
            speed_txt.split("/")[0].strip() if "/" in speed_txt else speed_txt.split(" ")[0],
            speed_txt,
        ),
        (
            "LLM-Trace-Hybrid 超体积",
            f"{llm_hyb_hv:.4f}" if isinstance(llm_hyb_hv, (int, float)) else "—",
            (
                f"Edge-LLM 对比 BlackBox-LLM ({llm_bb_hv:.4f}, p_holm={llm_p_bb:.4f})"
                if isinstance(llm_bb_hv, (int, float)) and isinstance(llm_p_bb, (int, float))
                else "多目标超体积均值 (并集冻结归一化)"
            ),
        ),
        (
            "模板自修复基准通过率",
            (
                f"{nl_pass1 * 100:.1f}% → {nl_pass3 * 100:.1f}%"
                if isinstance(nl_pass1, (int, float)) and isinstance(nl_pass3, (int, float))
                else "N/A"
            ),
            f"{nl_total} 例实测集 ({nl_models}) Pass@1 至 Pass@3",
        ),
    ]

    kpi_html = "".join(
        f"""
        <article class="kpi-cell">
          <div class="kpi-label">{html.escape(label)}</div>
          <div class="kpi-value">{html.escape(val)}</div>
          <div class="kpi-note">{html.escape(note)}</div>
        </article>"""
        for label, val, note in kpis
    )

    sim_cards_html = "".join(
        f"""
        <figure class="media-panel" data-lightbox-id="{html.escape(f['id'])}">
          <div class="media-frame">
            <img src="{f['src']}" alt="{html.escape(f['title'])}" loading="lazy">
          </div>
          <figcaption>
            <h3>{html.escape(f['title'])}</h3>
            <p>{html.escape(f['desc'])}</p>
          </figcaption>
        </figure>"""
        for f in figures_payload
        if f["group"] == "sim"
    )

    dse_cards_html = "".join(
        f"""
        <figure class="media-panel" data-lightbox-id="{html.escape(f['id'])}">
          <div class="media-frame">
            <img src="{f['src']}" alt="{html.escape(f['title'])}" loading="lazy">
          </div>
          <figcaption>
            <h3>{html.escape(f['title'])}</h3>
            <p>{html.escape(f['desc'])}</p>
          </figcaption>
        </figure>"""
        for f in figures_payload
        if f["group"] == "dse"
    )

    wave_cards_html = "".join(
        f"""
        <figure class="media-panel" data-lightbox-id="{html.escape(s['id'])}">
          <div class="media-frame">
            <img src="{s['src']}" alt="{html.escape(s['title'])}" loading="lazy">
          </div>
          <figcaption>
            <h3>{html.escape(s['title'])}</h3>
            <p>{html.escape(s['desc'])}</p>
          </figcaption>
        </figure>"""
        for s in shots_payload
    )

    audit_rows_data: list[tuple[str, str, str]] = [
        ("协议与解析对拍", "三方 0-ps 一致性 (Analytical / SystemC AT / SimPy)", parity_txt),
        ("C++ 内核性能", "QuickThreads Release vs Aligned SimPy (ResNet-18)", speed_txt),
        ("波形观测产物", "Perfetto Chrome Trace 与 VCD 信号文件", "edge_llm_crossbar_at.trace.json / .vcd"),
        ("实验运行清单", "RunManifest SHA-256 溯源", "results/runs/edge_llm_decode_manifests.json & edge_vision_resnet18_manifests.json"),
    ]
    if nl_bench:
        tel = nl_bench.get("telemetry", {})
        audit_rows_data.append(
            (
                "自然语言编译基准",
                f"NL2Template {nl_bench.get('total_cases', 50)} 例实测 ({nl_models})",
                f"Pass@1={nl_bench.get('pass_at_1_count', 0)}/{nl_bench.get('total_cases', 50)}, "
                f"Pass@3={nl_bench.get('pass_at_3_count', 0)}/{nl_bench.get('total_cases', 50)}, "
                f"Failed={nl_bench.get('failed_count', 0)}, Tokens={tel.get('total_tokens', 0):,}",
            )
        )
    if llm_block and llm_block.get("knee_point"):
        kp = llm_block["knee_point"]
        audit_rows_data.append(
            (
                "Edge-LLM 推荐膝点",
                f"{llm_block.get('pareto_count', 0)} 个帕累托最优解 TOPSIS 选型",
                f"{kp['topology']} / {kp['arbiter']} / {kp['bus_width_bits']}b@{kp['bus_freq_mhz']:.0f}MHz / "
                f"CIM={kp['cim_num_macros']} macros (TP={kp['throughput_gbps']:.2f} GB/s, "
                f"Cost={kp['normalized_cost']:.3f}, CPU P99={kp['cpu_p99_ns']:.2f} ns, Jain={kp['jains_fairness']:.3f})",
            )
        )
    if vis_block and vis_block.get("knee_point"):
        kpv = vis_block["knee_point"]
        audit_rows_data.append(
            (
                "Edge-Vision 推荐膝点",
                f"{vis_block.get('pareto_count', 0)} 个帕累托最优解 TOPSIS 选型",
                f"{kpv['topology']} / {kpv['arbiter']} / {kpv['bus_width_bits']}b@{kpv['bus_freq_mhz']:.0f}MHz / "
                f"CIM={kpv['cim_num_macros']} macros (TP={kpv['throughput_gbps']:.2f} GB/s, "
                f"Cost={kpv['normalized_cost']:.3f}, CPU P99={kpv['cpu_p99_ns']:.2f} ns, Jain={kpv['jains_fairness']:.3f})",
            )
        )

    audit_table_rows = "".join(
        f"""
        <tr>
          <td class="col-cat">{html.escape(cat)}</td>
          <td>{html.escape(item)}</td>
          <td class="num-cell">{html.escape(val)}</td>
        </tr>"""
        for cat, item, val in audit_rows_data
    )

    cat_map = {
        "basic_compliant": "基础合规场景",
        "multi_constraint": "多约束混合场景",
        "adversarial_invalid": "对抗违例用户意图",
    }
    nl_cat_rows = ""
    for c_key, c_obj in (nl_bench.get("category_breakdown") or {}).items():
        tot = int(c_obj.get("total", 0))
        p1 = int(c_obj.get("pass_at_1", 0))
        p3 = int(c_obj.get("pass_at_3", 0))
        rep = int(c_obj.get("repairs", 0))
        nl_cat_rows += f"""
        <tr>
          <td>{html.escape(cat_map.get(c_key, c_key))}</td>
          <td class="num-cell">{tot}</td>
          <td class="num-cell">{p1} / {tot}</td>
          <td class="num-cell status-ok">{p3} / {tot}</td>
          <td class="num-cell">{rep}</td>
        </tr>"""

    feat = nl_bench.get("featured_self_repair_trace") or {}
    feat_prompt = str(feat.get("prompt", "Live per-case trace logged under results/llm_sessions/"))
    feat_before = json.dumps(feat.get("initial_invalid_slaves", []), indent=2, ensure_ascii=False)
    feat_after = json.dumps(feat.get("repaired_valid_slaves", []), indent=2, ensure_ascii=False)

    dse_client_payload = {
        "edge_llm_decode": llm_block,
        "edge_vision_resnet18": vis_block,
    }
    lightbox_items = [
        {"id": x["id"], "title": x["title"], "desc": x["desc"], "src": x["src"]}
        for x in (figures_payload + shots_payload)
    ]

    html_doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>HeteroBus-DSE — 异构芯片总线架构设计空间探索控制台</title>
<style>
  :root {{
    --bg-canvas: #f4f5f7;
    --bg-surface: #ffffff;
    --bg-subtle: #f8fafc;
    --border-hairline: #e2e6ee;
    --border-strong: #cbd5e1;
    --text-primary: #0f172a;
    --text-secondary: #475569;
    --text-muted: #64748b;
    --accent: #1d4ed8;
    --accent-soft: #eff6ff;
    --status-pass: #15803d;
    --status-pass-bg: #f0fdf4;
    --status-warn: #b45309;
    --radius-md: 10px;
    --radius-sm: 6px;
    --shadow-sm: 0 1px 2px rgba(15, 23, 42, 0.04);
    --shadow-lg: 0 20px 50px rgba(15, 23, 42, 0.25);
  }}

  *, *::before, *::after {{ box-sizing: border-box; }}

  html {{ scroll-behavior: smooth; }}

  body {{
    margin: 0;
    background: var(--bg-canvas);
    color: var(--text-primary);
    font-family: "Inter", "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", system-ui, -apple-system, sans-serif;
    font-size: 0.9375rem;
    line-height: 1.6;
    -webkit-font-smoothing: antialiased;
  }}

  .topbar {{
    position: sticky;
    top: 0;
    z-index: 40;
    background: rgba(255, 255, 255, 0.9);
    backdrop-filter: blur(10px);
    border-bottom: 1px solid var(--border-hairline);
  }}

  .topbar-inner {{
    max-width: 1320px;
    margin: 0 auto;
    padding: 12px 24px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
    flex-wrap: wrap;
  }}

  .brand {{
    display: flex;
    align-items: baseline;
    gap: 12px;
  }}

  .brand-wordmark {{
    font-size: 1.125rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: var(--text-primary);
    white-space: nowrap;
  }}

  .brand-sub {{
    font-size: 0.8125rem;
    color: var(--text-muted);
  }}

  .nav-segmented {{
    display: inline-flex;
    background: var(--bg-canvas);
    border: 1px solid var(--border-hairline);
    border-radius: var(--radius-sm);
    padding: 3px;
    gap: 2px;
  }}

  .nav-tab {{
    appearance: none;
    border: 0;
    background: transparent;
    color: var(--text-secondary);
    font-family: inherit;
    font-size: 0.8125rem;
    font-weight: 500;
    padding: 6px 12px;
    border-radius: 4px;
    cursor: pointer;
    transition: background-color 150ms cubic-bezier(0.22, 1, 0.36, 1), color 150ms cubic-bezier(0.22, 1, 0.36, 1);
    white-space: nowrap;
  }}

  .nav-tab:hover {{ color: var(--text-primary); }}

  .nav-tab.active {{
    background: var(--bg-surface);
    color: var(--accent);
    box-shadow: var(--shadow-sm);
    font-weight: 600;
  }}

  .shell {{
    max-width: 1320px;
    margin: 0 auto;
    padding: 28px 24px 64px;
  }}

  .page-header {{
    margin-bottom: 24px;
    padding-bottom: 20px;
    border-bottom: 1px solid var(--border-hairline);
  }}

  .page-header h1 {{
    margin: 0 0 8px;
    font-size: 1.625rem;
    font-weight: 700;
    letter-spacing: -0.025em;
    line-height: 1.25;
  }}

  .page-header p {{
    margin: 0;
    max-width: 72ch;
    color: var(--text-secondary);
    font-size: 0.9375rem;
  }}

  .kpi-strip {{
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    background: var(--bg-surface);
    border: 1px solid var(--border-hairline);
    border-radius: var(--radius-md);
    overflow: hidden;
    margin-bottom: 28px;
    box-shadow: var(--shadow-sm);
  }}

  .kpi-cell {{
    padding: 18px 20px;
    border-right: 1px solid var(--border-hairline);
  }}

  .kpi-cell:last-child {{ border-right: 0; }}

  .kpi-label {{
    font-size: 0.8125rem;
    color: var(--text-muted);
    margin-bottom: 6px;
  }}

  .kpi-value {{
    font-size: 1.375rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    font-variant-numeric: tabular-nums;
    color: var(--text-primary);
    margin-bottom: 4px;
  }}

  .kpi-note {{
    font-size: 0.8125rem;
    color: var(--text-secondary);
    font-variant-numeric: tabular-nums;
  }}

  .section-block {{
    margin-bottom: 36px;
  }}

  .section-block.hidden {{ display: none; }}

  .section-head {{
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    gap: 16px;
    margin-bottom: 16px;
    flex-wrap: wrap;
  }}

  .section-head h2 {{
    margin: 0;
    font-size: 1.125rem;
    font-weight: 650;
    letter-spacing: -0.015em;
  }}

  .section-head p {{
    margin: 0;
    font-size: 0.8125rem;
    color: var(--text-muted);
  }}

  .surface-panel {{
    background: var(--bg-surface);
    border: 1px solid var(--border-hairline);
    border-radius: var(--radius-md);
    box-shadow: var(--shadow-sm);
    overflow: hidden;
  }}

  .table-wrap {{
    overflow-x: auto;
  }}

  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 0.8125rem;
    font-variant-numeric: tabular-nums;
  }}

  th, td {{
    padding: 11px 16px;
    text-align: left;
    border-bottom: 1px solid var(--border-hairline);
    vertical-align: middle;
  }}

  th {{
    background: var(--bg-subtle);
    color: var(--text-secondary);
    font-weight: 600;
  }}

  tr:last-child td {{ border-bottom: 0; }}

  tbody tr:hover {{ background: var(--bg-subtle); }}

  .col-cat {{ font-weight: 600; color: var(--text-primary); white-space: nowrap; }}
  .num-cell {{ font-variant-numeric: tabular-nums; }}
  .status-ok {{ color: var(--status-pass); font-weight: 600; }}
  .row-highlight {{ background: var(--accent-soft); }}
  .row-highlight td {{ font-weight: 600; }}

  .media-grid {{
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 20px;
  }}

  .media-panel {{
    margin: 0;
    background: var(--bg-surface);
    border: 1px solid var(--border-hairline);
    border-radius: var(--radius-md);
    box-shadow: var(--shadow-sm);
    overflow: hidden;
    cursor: zoom-in;
    transition: border-color 160ms cubic-bezier(0.22, 1, 0.36, 1), transform 160ms cubic-bezier(0.22, 1, 0.36, 1);
  }}

  .media-panel:hover {{
    border-color: var(--accent);
    transform: translateY(-2px);
  }}

  .media-frame {{
    background: #ffffff;
    padding: 12px 12px 4px;
    border-bottom: 1px solid var(--border-hairline);
  }}

  .media-frame img {{
    display: block;
    width: 100%;
    height: auto;
  }}

  .media-panel figcaption {{
    padding: 14px 16px 16px;
  }}

  .media-panel h3 {{
    margin: 0 0 6px;
    font-size: 0.9375rem;
    font-weight: 600;
    color: var(--text-primary);
  }}

  .media-panel p {{
    margin: 0;
    font-size: 0.8125rem;
    color: var(--text-secondary);
  }}

  .knee-grid {{
    display: grid;
    grid-template-columns: repeat(6, minmax(0, 1fr));
    border-top: 1px solid var(--border-hairline);
    background: var(--bg-subtle);
  }}

  .knee-item {{
    padding: 12px 16px;
    border-right: 1px solid var(--border-hairline);
  }}

  .knee-item:last-child {{ border-right: 0; }}
  .knee-k {{ font-size: 0.8125rem; color: var(--text-muted); }}
  .knee-v {{ font-size: 0.9375rem; font-weight: 650; font-variant-numeric: tabular-nums; margin-top: 2px; }}

  .split-2 {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 20px;
    margin-top: 20px;
  }}

  .code-pane {{
    background: var(--bg-surface);
    border: 1px solid var(--border-hairline);
    border-radius: var(--radius-md);
    overflow: hidden;
  }}

  .code-head {{
    padding: 10px 16px;
    font-size: 0.8125rem;
    font-weight: 600;
    border-bottom: 1px solid var(--border-hairline);
    background: var(--bg-subtle);
    color: var(--text-secondary);
  }}

  .code-head.err {{ color: var(--status-warn); }}
  .code-head.ok {{ color: var(--status-pass); background: var(--status-pass-bg); }}

  pre.json-pre {{
    margin: 0;
    padding: 14px 16px;
    font-size: 0.8125rem;
    line-height: 1.45;
    overflow-x: auto;
    color: var(--text-primary);
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  }}

  .prompt-box {{
    margin-top: 20px;
    padding: 14px 16px;
    background: var(--bg-surface);
    border: 1px solid var(--border-hairline);
    border-radius: var(--radius-md);
    font-size: 0.8125rem;
    color: var(--text-secondary);
  }}

  .lightbox {{
    position: fixed;
    inset: 0;
    z-index: 100;
    background: rgba(15, 23, 42, 0.78);
    display: none;
    align-items: center;
    justify-content: center;
    padding: 24px;
  }}

  .lightbox.open {{ display: flex; }}

  .lightbox-dialog {{
    background: var(--bg-surface);
    border-radius: var(--radius-md);
    max-width: 1160px;
    width: 100%;
    max-height: 92vh;
    display: flex;
    flex-direction: column;
    overflow: hidden;
    box-shadow: var(--shadow-lg);
  }}

  .lightbox-bar {{
    padding: 12px 18px;
    border-bottom: 1px solid var(--border-hairline);
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
  }}

  .lightbox-title {{ font-size: 0.9375rem; font-weight: 600; }}

  .lightbox-actions {{ display: flex; gap: 8px; }}

  .lb-btn {{
    border: 1px solid var(--border-strong);
    background: var(--bg-surface);
    color: var(--text-primary);
    border-radius: var(--radius-sm);
    padding: 4px 10px;
    font-size: 0.8125rem;
    cursor: pointer;
  }}

  .lb-btn:hover {{ background: var(--bg-subtle); }}

  .lightbox-body {{
    padding: 16px;
    overflow: auto;
    text-align: center;
    background: #ffffff;
  }}

  .lightbox-body img {{
    max-width: 100%;
    max-height: 72vh;
    height: auto;
  }}

  .lightbox-desc {{
    padding: 10px 18px 14px;
    font-size: 0.8125rem;
    color: var(--text-secondary);
    border-top: 1px solid var(--border-hairline);
    background: var(--bg-subtle);
  }}

  @media (max-width: 1024px) {{
    .kpi-strip {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
    .kpi-cell:nth-child(2) {{ border-right: 0; }}
    .kpi-cell:nth-child(1), .kpi-cell:nth-child(2) {{ border-bottom: 1px solid var(--border-hairline); }}
    .knee-grid {{ grid-template-columns: repeat(3, minmax(0, 1fr)); }}
  }}

  @media (max-width: 768px) {{
    .topbar-inner {{ padding: 10px 16px; }}
    .nav-segmented {{ max-width: 100%; overflow-x: auto; scrollbar-width: none; -webkit-overflow-scrolling: touch; }}
    .nav-segmented::-webkit-scrollbar {{ display: none; }}
    .shell {{ padding: 20px 16px 48px; }}
    .media-grid, .split-2 {{ grid-template-columns: 1fr; }}
    .kpi-strip {{ grid-template-columns: 1fr; }}
    .kpi-cell {{ border-right: 0; border-bottom: 1px solid var(--border-hairline); }}
    .kpi-cell:last-child {{ border-bottom: 0; }}
    .knee-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
  }}

  @media (prefers-reduced-motion: reduce) {{
    *, *::before, *::after {{ transition: none !important; scroll-behavior: auto !important; }}
  }}
</style>
</head>
<body>
  <header class="topbar">
    <div class="topbar-inner">
      <div class="brand">
        <span class="brand-wordmark">HeteroBus-DSE</span>
        <span class="brand-sub">异构芯片总线架构设计空间探索与验收控制台</span>
      </div>
      <nav class="nav-segmented" aria-label="视图切换">
        <button class="nav-tab active" data-view="all" type="button">全部视图</button>
        <button class="nav-tab" data-view="overview" type="button">核心指标</button>
        <button class="nav-tab" data-view="sim" type="button">仿真与分界</button>
        <button class="nav-tab" data-view="dse" type="button">双负载消融</button>
        <button class="nav-tab" data-view="wave" type="button">波形与模板编译</button>
      </nav>
    </div>
  </header>

  <main class="shell">
    <section class="page-header">
      <h1>基于事务级仿真的异构芯片总线架构设计空间探索</h1>
      <p>底层采用 C++17 Accellera SystemC 3.0.1 TLM-2.0（QuickThreads 用户态纤程引擎与进程隔离池），结合容量受限存内计算 Tiling 编译、四象限时间轴归因与大模型轨迹引导多目标寻优。</p>
    </section>

    <section class="kpi-strip" data-section="overview">
      {kpi_html}
    </section>

    <section class="section-block" data-section="overview">
      <div class="section-head">
        <h2>全链路核心验收摘要</h2>
        <p>汇总一致性对拍、仿真速率、模板编译与双场景推荐膝点实测结果</p>
      </div>
      <div class="surface-panel">
        <div class="table-wrap">
          <table>
            <thead>
              <tr><th>维度</th><th>验收项目</th><th>实测输出</th></tr>
            </thead>
            <tbody>
              {audit_table_rows}
            </tbody>
          </table>
        </div>
      </div>
    </section>

    <section class="section-block" data-section="sim">
      <div class="section-head">
        <h2>微架构仿真评估与瓶颈相变分析</h2>
        <p>点击任意图表可放大核验坐标细节（支持键盘左右键切换）</p>
      </div>
      <div class="media-grid">
        {sim_cards_html}
      </div>
    </section>

    <section class="section-block" data-section="dse">
      <div class="section-head">
        <h2>双场景多随机种子消融与帕累托决策</h2>
        <div class="nav-segmented" id="workload-switcher" aria-label="负载切换">
          <button class="nav-tab active" data-wl="edge_llm_decode" type="button">Edge-LLM Decode</button>
          <button class="nav-tab" data-wl="edge_vision_resnet18" type="button">Edge-Vision ResNet-18</button>
        </div>
      </div>
      <div class="surface-panel" style="margin-bottom: 20px;">
        <div class="table-wrap">
          <table id="dse-ablation-table">
            <thead>
              <tr>
                <th>优化算法</th>
                <th>5-Seed 超体积 (均值 ± 标准差)</th>
                <th>Mann–Whitney U 秩和 p 值 (对比 Hybrid)</th>
                <th>总耗时 (s/seed)</th>
                <th>优化器开销 (s)</th>
                <th>LLM 调用 / Tokens</th>
              </tr>
            </thead>
            <tbody id="dse-table-body"></tbody>
          </table>
        </div>
        <div class="knee-grid" id="knee-grid"></div>
      </div>
      <div class="media-grid">
        {dse_cards_html}
      </div>
    </section>

    <section class="section-block" data-section="wave">
      <div class="section-head">
        <h2>成对时序波形实证与自然语言模板编译基准</h2>
        <p>Perfetto 同窗对照、VCD 引脚信号波形与 {nl_total} 例实测自然语言模板编译自修复统计</p>
      </div>
      <div class="media-grid" style="margin-bottom: 20px;">
        {wave_cards_html}
      </div>
      <div class="surface-panel">
        <div class="table-wrap">
          <table>
            <thead>
              <tr><th>测试子集</th><th>用例数</th><th>Pass@1 (首次通过)</th><th>Pass@3 (自修复通过)</th><th>触发修复次数</th></tr>
            </thead>
            <tbody>
              {nl_cat_rows}
            </tbody>
          </table>
        </div>
      </div>
      <div class="prompt-box">
        <strong>实测日志溯源：</strong>
        {html.escape(feat_prompt)}
      </div>
      <div class="split-2">
        <div class="code-pane">
          <div class="code-head err">第 1 轮输出示例（若触发校验）</div>
          <pre class="json-pre">{html.escape(feat_before)}</pre>
        </div>
        <div class="code-pane">
          <div class="code-head ok">自修复后合法输出示例</div>
          <pre class="json-pre">{html.escape(feat_after)}</pre>
        </div>
      </div>
    </section>
  </main>

  <div class="lightbox" id="lightbox" role="dialog" aria-modal="true" aria-label="图表放大预览">
    <div class="lightbox-dialog">
      <div class="lightbox-bar">
        <span class="lightbox-title" id="lb-title"></span>
        <div class="lightbox-actions">
          <button class="lb-btn" id="lb-prev" type="button">上一张</button>
          <button class="lb-btn" id="lb-next" type="button">下一张</button>
          <button class="lb-btn" id="lb-close" type="button">关闭 (Esc)</button>
        </div>
      </div>
      <div class="lightbox-body">
        <img id="lb-img" src="" alt="">
      </div>
      <div class="lightbox-desc" id="lb-desc"></div>
    </div>
  </div>

<script>
(function() {{
  const dseData = {json.dumps(dse_client_payload, ensure_ascii=False)};
  const gallery = {json.dumps(lightbox_items, ensure_ascii=False)};

  // View tab switcher
  const viewTabs = document.querySelectorAll('.topbar .nav-tab');
  const sections = document.querySelectorAll('[data-section]');
  viewTabs.forEach(btn => {{
    btn.addEventListener('click', () => {{
      viewTabs.forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      const v = btn.dataset.view;
      sections.forEach(sec => {{
        if (v === 'all' || sec.dataset.section === v) {{
          sec.classList.remove('hidden');
        }} else {{
          sec.classList.add('hidden');
        }}
      }});
    }});
  }});

  // Dual-workload DSE table renderer
  function renderDseTable(wlKey) {{
    const block = dseData[wlKey];
    const tbody = document.getElementById('dse-table-body');
    const kneeGrid = document.getElementById('knee-grid');
    if (!block || !block.final_hv_stats) {{
      tbody.innerHTML = '<tr><td colspan="6">暂无该负载统计数据</td></tr>';
      kneeGrid.innerHTML = '';
      return;
    }}
    const stats = block.final_hv_stats;
    const pvals = block.holm_adjusted_p_values || block.wilcoxon_p_values_llm_hybrid_greater_than || {{}};
    const a12s = block.vargha_delaney_a12 || {{}};
    const ledger = block.cost_ledger || {{}};
    const order = [
      'BoTorch-qNEHVI',
      'LLM-Trace-Hybrid',
      'Rule-Trace-Hybrid',
      'MOTPE',
      'BlackBox-LLM',
      'Sobol',
      'NSGA-II'
    ];
    const rows = [];
    order.forEach(algo => {{
      const st = stats[algo];
      if (!st) return;
      const lg = ledger[algo] || {{}};
      const pv = pvals[algo];
      const a12 = a12s[algo];
      const pTxt = algo === 'LLM-Trace-Hybrid'
        ? '基准 (Hybrid)'
        : (pv !== undefined ? `${{Number(pv).toFixed(4)}} (A12=${{a12 !== undefined ? Number(a12).toFixed(2) : '—'}})` : '—');
      const cls = algo === 'LLM-Trace-Hybrid' ? ' class="row-highlight"' : '';
      const calls = lg.llm_calls_per_seed ? `${{Math.round(lg.llm_calls_per_seed)}} 次 / ${{Math.round(lg.llm_tokens_per_seed || 0).toLocaleString()}}` : '0 / 0';
      rows.push(`<tr${{cls}}>
        <td class="col-cat">${{algo}}</td>
        <td class="num-cell">${{Number(st.mean).toFixed(4)}} ± ${{Number(st.std).toFixed(4)}}</td>
        <td class="num-cell">${{pTxt}}</td>
        <td class="num-cell">${{lg.mean_total_wall_s !== undefined ? Number(lg.mean_total_wall_s).toFixed(2) + ' s' : '—'}}</td>
        <td class="num-cell">${{lg.mean_opt_overhead_s !== undefined ? Number(lg.mean_opt_overhead_s).toFixed(2) + ' s' : '—'}}</td>
        <td class="num-cell">${{calls}}</td>
      </tr>`);
    }});
    tbody.innerHTML = rows.join('');

    const kp = block.knee_point;
    if (kp) {{
      const items = [
        ['推荐拓扑 / 仲裁', `${{kp.topology}} / ${{kp.arbiter}}`],
        ['总线位宽与频率', `${{kp.bus_width_bits}}b @ ${{kp.bus_freq_mhz}} MHz`],
        ['系统有效吞吐', `${{Number(kp.throughput_gbps).toFixed(2)}} GB/s`],
        ['归一化成本代理', `${{Number(kp.normalized_cost).toFixed(3)}}`],
        ['CPU P99 尾延迟', `${{Number(kp.cpu_p99_ns).toFixed(2)}} ns`],
        ['Jain 公平性指数', `${{Number(kp.jains_fairness).toFixed(3)}}`],
      ];
      kneeGrid.innerHTML = items.map(([k, v]) => `
        <div class="knee-item">
          <div class="knee-k">${{k}}</div>
          <div class="knee-v">${{v}}</div>
        </div>
      `).join('');
    }} else {{
      kneeGrid.innerHTML = '';
    }}
  }}

  const wlTabs = document.querySelectorAll('#workload-switcher .nav-tab');
  wlTabs.forEach(btn => {{
    btn.addEventListener('click', () => {{
      wlTabs.forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      renderDseTable(btn.dataset.wl);
    }});
  }});
  renderDseTable('edge_llm_decode');

  // Lightbox viewer
  const lb = document.getElementById('lightbox');
  const lbImg = document.getElementById('lb-img');
  const lbTitle = document.getElementById('lb-title');
  const lbDesc = document.getElementById('lb-desc');
  let curIdx = 0;

  function openLightbox(idx) {{
    if (!gallery.length) return;
    curIdx = (idx + gallery.length) % gallery.length;
    const item = gallery[curIdx];
    lbImg.src = item.src;
    lbImg.alt = item.title;
    lbTitle.textContent = `${{item.title}} (${{curIdx + 1}} / ${{gallery.length}})`;
    lbDesc.textContent = item.desc;
    lb.classList.add('open');
  }}

  document.querySelectorAll('[data-lightbox-id]').forEach(el => {{
    el.addEventListener('click', () => {{
      const id = el.dataset.lightboxId;
      const idx = gallery.findIndex(g => g.id === id);
      if (idx >= 0) openLightbox(idx);
    }});
  }});

  document.getElementById('lb-prev').addEventListener('click', () => openLightbox(curIdx - 1));
  document.getElementById('lb-next').addEventListener('click', () => openLightbox(curIdx + 1));
  document.getElementById('lb-close').addEventListener('click', () => lb.classList.remove('open'));
  lb.addEventListener('click', (e) => {{ if (e.target === lb) lb.classList.remove('open'); }});
  document.addEventListener('keydown', (e) => {{
    if (!lb.classList.contains('open')) return;
    if (e.key === 'Escape') lb.classList.remove('open');
    if (e.key === 'ArrowLeft') openLightbox(curIdx - 1);
    if (e.key === 'ArrowRight') openLightbox(curIdx + 1);
  }});
}})();
</script>
</body>
</html>
"""
    out_html.write_text(html_doc, encoding="utf-8")
    return out_html


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Build HeteroBus-DSE HTML audit dashboard (stdlib only)")
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--out-html", type=Path, required=True)
    parser.add_argument("--embed-base64", action="store_true")
    args = parser.parse_args()
    build_audit_dashboard_html(
        out_html=args.out_html,
        figures_dir=args.results_dir / "figures",
        embed_base64=args.embed_base64,
        results_dir=args.results_dir,
    )
    print(f"Dashboard written to {args.out_html}")
