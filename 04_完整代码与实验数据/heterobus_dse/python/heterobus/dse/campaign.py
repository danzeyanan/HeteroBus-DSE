"""Multi-seed DSE Campaign Orchestrator with SQLite persistence and statistical testing."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from heterobus.ai.hybrid_warmstart_dse import (
    run_blackbox_1opt_explorer,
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
    compute_hypervolume,
    hypervolume_convergence_curve,
    pareto_front,
    select_knee_point_topsis,
    wilcoxon_ranksum_test,
)
from heterobus.dse.space import DseEvaluator, EvalRecord


@dataclass
class CampaignSummary:
    algorithms: list[str]
    seeds: list[int]
    budget: int
    hv_curves: dict[str, list[list[float]]]  # algo -> [seed_curves]
    final_hvs: dict[str, list[float]]
    p_values_vs_hybrid: dict[str, float]
    primary_hybrid_name: str
    all_records: dict[str, list[EvalRecord]]
    pareto_records: list[EvalRecord]
    knee_point: EvalRecord | None


def run_multi_seed_campaign(
    evaluator_factory: Any,
    algorithms: list[str],
    seeds: list[int],
    budget: int = 40,
    db_path: Path | None = None,
    llm_client: LLMClient | None = None,
) -> CampaignSummary:
    """Run all selected algorithms across multiple random seeds and compute HV + Wilcoxon stats."""
    hv_curves: dict[str, list[list[float]]] = {a: [] for a in algorithms}
    final_hvs: dict[str, list[float]] = {a: [] for a in algorithms}
    all_records: dict[str, list[EvalRecord]] = {a: [] for a in algorithms}
    pooled: list[EvalRecord] = []

    for algo in algorithms:
        for seed in seeds:
            ev: DseEvaluator = evaluator_factory()
            if algo == "Sobol":
                recs = run_sobol_explorer(ev, budget=budget, seed=seed)
            elif algo == "NSGA-II":
                recs = run_nsga2_explorer(ev, budget=budget, seed=seed)
            elif algo == "MOTPE":
                recs = run_motpe_explorer(ev, budget=budget, seed=seed)
            elif algo == "BoTorch-qNEHVI":
                recs = run_botorch_qnehvi_explorer(ev, budget=budget, seed=seed)
            elif algo in ("BlackBox-1Opt", "BlackBox-LLM"):
                recs = run_blackbox_1opt_explorer(ev, budget=budget, seed=seed)
            elif algo in ("Trace-Rule-Hybrid", "Rule-Trace-WarmStart", "Trace-Hybrid-DSE"):
                # Explicitly offline deterministic physical-rule trace warm-start + MOTPE
                recs = run_trace_guided_hybrid_dse(
                    ev,
                    budget=budget,
                    seed=seed,
                    warmstart_rounds=min(12, max(6, budget // 3)),
                    llm_client=None,
                )
            elif algo == "LLM-Trace-WarmStart":
                # Live API or deterministic replay LLM Proposer-Critic + MOTPE
                client = llm_client or LLMClient()
                recs = run_trace_guided_hybrid_dse(
                    ev,
                    budget=budget,
                    seed=seed,
                    warmstart_rounds=min(12, max(6, budget // 3)),
                    llm_client=client,
                )
            else:
                raise ValueError(f"Unknown DSE algorithm: {algo}")

            curve = hypervolume_convergence_curve(recs)
            while len(curve) < budget:
                curve.append(curve[-1] if curve else 0.0)
            hv_curves[algo].append(curve[:budget])
            final_hvs[algo].append(compute_hypervolume(recs))
            all_records[algo].extend(recs)
            pooled.extend(recs)

    primary_hybrid = ""
    for candidate_name in ("LLM-Trace-WarmStart", "Trace-Rule-Hybrid", "Rule-Trace-WarmStart", "Trace-Hybrid-DSE"):
        if candidate_name in final_hvs:
            primary_hybrid = candidate_name
            break

    p_values: dict[str, float] = {}
    if primary_hybrid:
        hyb = final_hvs[primary_hybrid]
        for algo, vals in final_hvs.items():
            if algo == primary_hybrid:
                continue
            _, pval = wilcoxon_ranksum_test(hyb, vals)
            p_values[algo] = pval

    pf = pareto_front(pooled)
    knee = select_knee_point_topsis(pf)

    if db_path is not None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(db_path))
        cur = conn.cursor()
        cur.execute(
            """CREATE TABLE IF NOT EXISTS dse_evals (
                algo TEXT, seed INT, eval_idx INT, topology TEXT, arbiter TEXT,
                bus_width INT, bus_freq REAL, cim_macros INT,
                throughput_gbps REAL, normalized_cost REAL, cpu_p99_ns REAL
            )"""
        )
        cur.execute("DELETE FROM dse_evals")
        for algo in algorithms:
            per_seed = len(all_records[algo]) // max(1, len(seeds))
            for idx, r in enumerate(all_records[algo]):
                s_val = seeds[min(len(seeds) - 1, idx // max(1, per_seed))]
                cur.execute(
                    "INSERT INTO dse_evals VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        algo,
                        s_val,
                        r.eval_idx,
                        r.design.topology,
                        r.design.arbiter,
                        r.design.bus_width_bits,
                        r.design.bus_freq_mhz,
                        r.design.cim_num_macros,
                        r.throughput_gbps,
                        r.normalized_cost,
                        r.cpu_p99_ns,
                    ),
                )
        conn.commit()
        conn.close()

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
    )


def export_campaign_json(summary: CampaignSummary, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "budget": summary.budget,
        "seeds": summary.seeds,
        "primary_hybrid_algorithm": summary.primary_hybrid_name,
        "final_hv_stats": {
            algo: {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals)),
                "values": vals,
            }
            for algo, vals in summary.final_hvs.items()
        },
        "wilcoxon_p_values_hybrid_greater_than": summary.p_values_vs_hybrid,
        "pareto_count": len(summary.pareto_records),
        "knee_point": summary.knee_point.to_summary_dict() if summary.knee_point else None,
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
