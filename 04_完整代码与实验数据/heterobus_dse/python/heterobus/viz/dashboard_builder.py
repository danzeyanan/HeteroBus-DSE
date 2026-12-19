"""HTML audit dashboard builder (Python stdlib + HTML template)."""

from __future__ import annotations

import base64
import html
import json
import re
from pathlib import Path
from typing import Any


def _safe_script_json(payload: Any) -> str:
    """Serialize JSON safely for inline <script> contexts."""
    raw = json.dumps(payload, ensure_ascii=False)
    return (
        raw.replace("</", "<\\/")
        .replace("<!--", "<\\!--")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )

_CAT_ZH = {
    "basic_compliant": "基础合规场景",
    "multi_constraint": "多约束混合场景",
    "adversarial_invalid": "对抗违例用户意图",
}


def _load_json_if_exists(path: Path | None) -> dict[str, Any]:
    if path is None or not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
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


def _render_media_cards(items: list[dict[str, str]]) -> str:
    return "".join(
        f"""
        <figure class="media-panel" data-lightbox-id="{html.escape(item['id'])}">
          <div class="media-frame">
            <img src="{html.escape(item['src'], quote=True)}" alt="{html.escape(item['title'])}" loading="lazy">
          </div>
          <figcaption>
            <h3>{html.escape(item['title'])}</h3>
            <p>{html.escape(item['desc'])}</p>
          </figcaption>
        </figure>"""
        for item in items
    )


def _render_nl_repair_section(nl_bench: dict[str, Any]) -> str:
    cases = nl_bench.get("cases")
    if not isinstance(cases, list):
        return ""
    repaired = [c for c in cases if isinstance(c, dict) and int(c.get("repair_rounds", 0)) > 0]
    if not repaired:
        return ""

    picked: list[dict[str, Any]] = []
    passed_case = next(
        (c for c in repaired if c.get("validation_passed") and c.get("smoke_sim_ok")), None
    )
    failed_case = next(
        (c for c in repaired if not (c.get("validation_passed") and c.get("smoke_sim_ok"))), None
    )
    for cand in (passed_case, failed_case):
        if cand is not None and cand not in picked:
            picked.append(cand)
    for cand in repaired:
        if len(picked) >= 2:
            break
        if cand not in picked:
            picked.append(cand)

    panes: list[str] = []
    for c in picked[:2]:
        cid = str(c.get("id", "unknown"))
        cat = _CAT_ZH.get(str(c.get("category", "")), str(c.get("category", "")))
        ok = bool(c.get("validation_passed")) and bool(c.get("smoke_sim_ok"))
        rr = int(c.get("repair_rounds", 0))
        head_cls = "ok" if ok else "err"
        status_txt = "修复通过" if ok else "达上限仍失败"
        log_lines = [str(line) for line in (c.get("guardrail_log") or [])]
        body = "\n".join(log_lines) if log_lines else "(无护栏日志)"
        panes.append(
            f"""
        <div class="code-pane">
          <div class="code-head {head_cls}">{html.escape(cid)} · {html.escape(cat)} · {status_txt}（修复 {rr} 轮）</div>
          <pre class="json-pre">{html.escape(body)}</pre>
        </div>"""
        )
    return f'<div class="split-2">{"".join(panes)}</div>'


def build_audit_dashboard_html(
    out_html: Path,
    figures_dir: Path,
    summary_stats: dict[str, Any] | None = None,
    embed_base64: bool = False,
    results_dir: Path | None = None,
) -> Path:
    """Build a self-contained HTML audit console from the template and result JSON artifacts."""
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
            "展示 Shared Bus、两级 BridgeSC 分层总线与 Crossbar 在三类异构负载下的系统吞吐与 CPU P99 尾延迟。",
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
            "基于并集冻结归一化空间与 Holm 校正检验，对比 LLM-Trace-Hybrid、BlackBox-LLM、Rule-Trace-Hybrid、BoTorch-qNEHVI、MOTPE、NSGA-II 与 Sobol。",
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

    sim_cards_html = _render_media_cards([f for f in figures_payload if f["group"] == "sim"])
    dse_cards_html = _render_media_cards([f for f in figures_payload if f["group"] == "dse"])
    wave_cards_html = _render_media_cards(shots_payload)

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

    nl_cat_rows = ""
    for c_key, c_obj in (nl_bench.get("category_breakdown") or {}).items():
        tot = int(c_obj.get("total", 0))
        p1 = int(c_obj.get("pass_at_1", 0))
        p3 = int(c_obj.get("pass_at_3", 0))
        rep = int(c_obj.get("repairs", 0))
        nl_cat_rows += f"""
        <tr>
          <td>{html.escape(_CAT_ZH.get(c_key, c_key))}</td>
          <td class="num-cell">{tot}</td>
          <td class="num-cell">{p1} / {tot}</td>
          <td class="num-cell status-ok">{p3} / {tot}</td>
          <td class="num-cell">{rep}</td>
        </tr>"""

    nl_repair_html = _render_nl_repair_section(nl_bench)
    dse_client_payload = {
        "edge_llm_decode": llm_block,
        "edge_vision_resnet18": vis_block,
    }
    lightbox_items = [
        {"id": x["id"], "title": x["title"], "desc": x["desc"], "src": x["src"]}
        for x in (figures_payload + shots_payload)
    ]

    template_path = Path(__file__).with_name("templates") / "audit_dashboard.html"
    html_doc = template_path.read_text(encoding="utf-8")
    replacements = {
        "__KPI_HTML__": kpi_html,
        "__AUDIT_TABLE_ROWS__": audit_table_rows,
        "__SIM_CARDS_HTML__": sim_cards_html,
        "__DSE_CARDS_HTML__": dse_cards_html,
        "__WAVE_CARDS_HTML__": wave_cards_html,
        "__NL_TOTAL__": html.escape(str(nl_total)),
        "__NL_CAT_ROWS__": nl_cat_rows,
        "__NL_REPAIR_HTML__": nl_repair_html,
        "__DSE_CLIENT_JSON__": _safe_script_json(dse_client_payload),
        "__LIGHTBOX_JSON__": _safe_script_json(lightbox_items),
    }
    pattern = re.compile("|".join(re.escape(k) for k in replacements))
    html_doc = pattern.sub(lambda m: replacements[m.group(0)], html_doc)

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
