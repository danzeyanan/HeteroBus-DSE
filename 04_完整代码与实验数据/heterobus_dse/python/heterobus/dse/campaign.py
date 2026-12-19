"""Multi-seed DSE campaign runner with independent caches, union-frozen HV, Holm & A12 stats."""

from __future__ import annotations

import json
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from heterobus.ai.hybrid_warmstart_dse import (
    run_blackbox_1opt_explorer,
    run_blackbox_llm_dse,
    run_trace_guided_hybrid_dse,
)
from heterobus.ai.llm_client import LLMClient
from heterobus.dse.explorers import (
    run_botorch_qnehvi_explorer,
    run_motpe_explorer,
    run_nsga2_explorer,
    run_sobol_explorer,
)
from heterobus.dse.pareto_metrics import (
    FrozenObjectiveBounds,
    compute_frozen_bounds,
    compute_hypervolume,
    holm_bonferroni_adjust,
    hypervolume_convergence_curve,
    pareto_front,
    select_knee_point_topsis,
    vargha_delaney_a12,
    wilcoxon_ranksum_test,
)
from heterobus.dse.space import DseEvaluator, EvalRecord


@dataclass
class CampaignSummary:
    algorithms: list[str]
    seeds: list[int]
    budget: int
    hv_curves: dict[str, list[list[float]]]
    final_hvs: dict[str, list[float]]
    p_values_vs_hybrid: dict[str, float]
    primary_hybrid_name: str
    all_records: dict[str, list[EvalRecord]]
    pareto_records: list[EvalRecord]
    knee_point: EvalRecord | None
    frozen_bounds: FrozenObjectiveBounds | None = None
    holm_p_values_vs_hybrid: dict[str, float] = field(default_factory=dict)
    a12_vs_hybrid: dict[str, float] = field(default_factory=dict)
    wall_times_s: dict[str, list[float]] = field(default_factory=dict)
    sim_times_s: dict[str, list[float]] = field(default_factory=dict)


def dispatch_algorithm(
    algo: str,
    evaluator: DseEvaluator,
    budget: int,
    seed: int,
    *,
    llm_client: LLMClient | None = None,
    workload_label: str = "",
    warmstart_rounds: int | None = None,
    batch_size: int = 4,
) -> list[EvalRecord]:
    """Run a single seed of a canonical DSE algorithm against an isolated evaluator."""
    ws_rounds = min(12, max(6, budget // 3)) if warmstart_rounds is None else warmstart_rounds
    if algo == "Sobol":
        return run_sobol_explorer(evaluator, budget=budget, seed=seed)
    if algo == "NSGA-II":
        return run_nsga2_explorer(evaluator, budget=budget, seed=seed)
    if algo == "MOTPE":
        return run_motpe_explorer(evaluator, budget=budget, seed=seed)
    if algo == "BoTorch-qNEHVI":
        return run_botorch_qnehvi_explorer(evaluator, budget=budget, seed=seed)
    if algo == "BlackBox-1Opt":
        return run_blackbox_1opt_explorer(evaluator, budget=budget, seed=seed)
    if algo == "BlackBox-LLM":
        return run_blackbox_llm_dse(
            evaluator,
            budget=budget,
            seed=seed,
            warmstart_rounds=ws_rounds,
            llm_client=llm_client or LLMClient(),
            workload_label=workload_label,
            batch_size=batch_size,
        )
    if algo == "Rule-Trace-Hybrid":
        return run_trace_guided_hybrid_dse(
            evaluator,
            budget=budget,
            seed=seed,
            warmstart_rounds=ws_rounds,
            llm_client=None,
            workload_label=workload_label,
        )
    if algo == "LLM-Trace-Hybrid":
        return run_trace_guided_hybrid_dse(
            evaluator,
            budget=budget,
            seed=seed,
            warmstart_rounds=ws_rounds,
            llm_client=llm_client or LLMClient(),
            workload_label=workload_label,
            batch_size=batch_size,
        )
    raise ValueError(f"Unknown DSE algorithm: {algo}")


def summarize_campaign(
    algorithms: list[str],
    seeds: list[int],
    budget: int,
    raw_records: dict[str, list[list[EvalRecord]]],
    *,
    wall_times_s: dict[str, list[float]] | None = None,
    sim_times_s: dict[str, list[float]] | None = None,
) -> CampaignSummary:
    """Compute union-frozen HV curves, Holm-Bonferroni p-values, A12, Pareto front, and knee point."""
    all_records: dict[str, list[EvalRecord]] = {a: [] for a in algorithms}
    pooled: list[EvalRecord] = []
    for algo in algorithms:
        for recs in raw_records[algo]:
            all_records[algo].extend(recs)
            pooled.extend(recs)

    frozen_bounds = compute_frozen_bounds(pooled)
    hv_curves: dict[str, list[list[float]]] = {a: [] for a in algorithms}
    final_hvs: dict[str, list[float]] = {a: [] for a in algorithms}
    for algo in algorithms:
        for recs in raw_records[algo]:
            curve = hypervolume_convergence_curve(recs, bounds=frozen_bounds)
            while len(curve) < budget:
                curve.append(curve[-1] if curve else 0.0)
            hv_curves[algo].append(curve[:budget])
            final_hvs[algo].append(compute_hypervolume(recs, bounds=frozen_bounds))

    primary_hybrid = ""
    for candidate_name in ("LLM-Trace-Hybrid", "Rule-Trace-Hybrid"):
        if candidate_name in final_hvs:
            primary_hybrid = candidate_name
            break

    p_values: dict[str, float] = {}
    a12_vals: dict[str, float] = {}
    if primary_hybrid:
        hyb = final_hvs[primary_hybrid]
        for algo, vals in final_hvs.items():
            if algo == primary_hybrid:
                continue
            _, pval = wilcoxon_ranksum_test(hyb, vals)
            p_values[algo] = float(pval)
            a12_vals[algo] = float(vargha_delaney_a12(hyb, vals))
    holm_p = holm_bonferroni_adjust(p_values)

    pf = pareto_front(pooled, bounds=frozen_bounds)
    knee = select_knee_point_topsis(pf, bounds=frozen_bounds)

    return CampaignSummary(
        algorithms=algorithms,
        seeds=seeds,
        budget=budget,
        hv_curves=hv_curves,
        final_hvs=final_hvs,
        p_values_vs_hybrid=p_values,
        primary_hybrid_name=primary_hybrid,
        all_records=all_records,
        pareto_records=pf,
        knee_point=knee,
        frozen_bounds=frozen_bounds,
        holm_p_values_vs_hybrid=holm_p,
        a12_vs_hybrid=a12_vals,
        wall_times_s=wall_times_s if wall_times_s is not None else {a: [] for a in algorithms},
        sim_times_s=sim_times_s if sim_times_s is not None else {a: [] for a in algorithms},
    )


def run_multi_seed_campaign(
    evaluator_factory: Any,
    algorithms: list[str],
    seeds: list[int],
    budget: int = 40,
    db_path: Path | None = None,
    llm_client: LLMClient | None = None,
    workload_label: str = "",
) -> CampaignSummary:
    """Run all selected algorithms across seeds with independent caches and union-frozen HV."""
    raw_records: dict[str, list[list[EvalRecord]]] = {a: [] for a in algorithms}
    wall_times_s: dict[str, list[float]] = {a: [] for a in algorithms}
    sim_times_s: dict[str, list[float]] = {a: [] for a in algorithms}

    def _run_seed(algo: str, seed: int) -> tuple[list[EvalRecord], float, float]:
        ev: DseEvaluator = evaluator_factory()
        t0 = time.perf_counter()
        recs = dispatch_algorithm(
            algo,
            ev,
            budget=budget,
            seed=seed,
            llm_client=llm_client,
            workload_label=workload_label,
        )
        return recs, (time.perf_counter() - t0), ev.sim_wall_s

    for algo in algorithms:
        algo_t0 = time.perf_counter()
        if algo == "BoTorch-qNEHVI":
            seed_results = [_run_seed(algo, seed) for seed in seeds]
        else:
            with ThreadPoolExecutor(max_workers=min(2, max(1, len(seeds)))) as ex:
                seed_results = list(ex.map(lambda s: _run_seed(algo, s), seeds))
        for recs, w_s, s_s in seed_results:
            wall_times_s[algo].append(w_s)
            sim_times_s[algo].append(s_s)
            raw_records[algo].append(recs)
        print(
            f"[campaign] {algo}: {len(seeds)} seeds done in {time.perf_counter() - algo_t0:.1f}s",
            flush=True,
        )

    summary = summarize_campaign(
        algorithms=algorithms,
        seeds=seeds,
        budget=budget,
        raw_records=raw_records,
        wall_times_s=wall_times_s,
        sim_times_s=sim_times_s,
    )

    if db_path is not None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(db_path))
        try:
            with conn:
                cur = conn.cursor()
                cur.execute(
                    """CREATE TABLE IF NOT EXISTS dse_evals (
                        algo TEXT, seed INT, eval_idx INT, topology TEXT, arbiter TEXT,
                        bus_width INT, bus_freq REAL, max_burst INT, fifo_depth INT,
                        cim_macros INT, split_rw INT,
                        throughput_gbps REAL, normalized_cost REAL, cpu_p99_ns REAL
                    )"""
                )
                cur.execute("DELETE FROM dse_evals")
                for algo in algorithms:
                    for s_val, recs in zip(seeds, raw_records[algo]):
                        for r in recs:
                            cur.execute(
                                "INSERT INTO dse_evals VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                                (
                                    algo,
                                    s_val,
                                    r.eval_idx,
                                    r.design.topology,
                                    r.design.arbiter,
                                    r.design.bus_width_bits,
                                    r.design.bus_freq_mhz,
                                    r.design.max_burst_beats,
                                    r.design.ingress_fifo_depth,
                                    r.design.cim_num_macros,
                                    1 if r.design.split_rw_channels else 0,
                                    r.throughput_gbps,
                                    r.normalized_cost,
                                    r.cpu_p99_ns,
                                ),
                            )
        finally:
            conn.close()

    return summary


def export_campaign_json(summary: CampaignSummary, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "budget": summary.budget,
        "seeds": summary.seeds,
        "primary_hybrid_algorithm": summary.primary_hybrid_name,
        "frozen_bounds": summary.frozen_bounds.to_dict() if summary.frozen_bounds else None,
        "final_hv_stats": {
            algo: {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals)),
                "values": vals,
            }
            for algo, vals in summary.final_hvs.items()
        },
        "wilcoxon_p_values_hybrid_greater_than": summary.p_values_vs_hybrid,
        "holm_adjusted_p_values": summary.holm_p_values_vs_hybrid,
        "vargha_delaney_a12": summary.a12_vs_hybrid,
        "pareto_count": len(summary.pareto_records),
        "knee_point": summary.knee_point.to_summary_dict() if summary.knee_point else None,
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
