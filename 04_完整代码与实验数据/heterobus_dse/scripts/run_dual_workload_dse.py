"""Dual-Workload 7-Algorithm 10-Seed Honest DSE Ablation with Live LLM Sessions, Cost Ledger & Manifests."""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from heterobus.ai.hybrid_warmstart_dse import (
    run_blackbox_llm_dse,
    run_trace_guided_hybrid_dse,
)
from heterobus.ai.llm_client import LLMClient
from heterobus.analytical.cost_proxy import load_cost_weights
from heterobus.dse.campaign import CampaignSummary
from heterobus.dse.explorers import (
    run_botorch_qnehvi_explorer,
    run_motpe_explorer,
    run_nsga2_explorer,
    run_sobol_explorer,
)
from heterobus.dse.pareto_metrics import (
    compute_frozen_bounds,
    compute_hypervolume,
    holm_bonferroni_adjust,
    hypervolume_convergence_curve,
    pareto_front,
    select_knee_point_topsis,
    vargha_delaney_a12,
    wilcoxon_ranksum_test,
)
from heterobus.dse.space import DesignPoint, DseEvaluator, EvalRecord
from heterobus.engine_client.systemc_pool import PersistentSystemCPool, find_worker_binary
from heterobus.experiments.manifest import build_run_manifest
from heterobus.schemas.architecture import ArchitectureSpec
from heterobus.viz.plots import plot_fig7_pareto_topsis
from heterobus.workloads.nn_dag_compiler import load_nn_layers

ALGORITHMS = [
    "Sobol",
    "NSGA-II",
    "MOTPE",
    "BoTorch-qNEHVI",
    "BlackBox-LLM",
    "Rule-Trace-Hybrid",
    "LLM-Trace-Hybrid",
]


def _run_workload_campaign(
    root: Path,
    worker_path: Path,
    workload_slug: str,
    workload_label: str,
    base_arch: ArchitectureSpec,
    nn_layers: tuple[str, list[Any]],
    cost_weights: dict[str, Any],
    pool: PersistentSystemCPool,
    replay_cache_path: Path,
    sessions_dir: Path,
    seeds: list[int],
    budget: int,
    use_replay: bool,
    selected_algos: list[str] | None = None,
) -> tuple[dict[str, Any], CampaignSummary, list[dict[str, Any]], dict[str, dict[str, Any]]]:
    raw_records: dict[str, list[list[EvalRecord]]] = {a: [] for a in ALGORITHMS}
    wall_times_s: dict[str, list[float]] = {a: [] for a in ALGORITHMS}
    sim_times_s: dict[str, list[float]] = {a: [] for a in ALGORITHMS}
    llm_tokens: dict[str, int] = {a: 0 for a in ALGORITHMS}
    llm_prompt_tokens: dict[str, int] = {a: 0 for a in ALGORITHMS}
    llm_cached_tokens: dict[str, int] = {a: 0 for a in ALGORITHMS}
    llm_reasoning_tokens: dict[str, int] = {a: 0 for a in ALGORITHMS}
    llm_calls: dict[str, int] = {a: 0 for a in ALGORITHMS}
    llm_lat_ms: dict[str, float] = {a: 0.0 for a in ALGORITHMS}
    api_models_seen: set[str] = set()
    all_records: dict[str, list[EvalRecord]] = {a: [] for a in ALGORITHMS}
    pooled: list[EvalRecord] = []
    manifests: list[dict[str, Any]] = []
    merged_replay: dict[str, dict[str, Any]] = {}
    ckpt_dir = root / "results" / "runs"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    target_algos = set(selected_algos or ALGORITHMS)

    def _run_single(algo: str, seed: int) -> tuple[list[EvalRecord], float, float, dict[str, Any] | None, dict[str, Any], dict[str, dict[str, Any]]]:
        # Strictly isolated empty evaluator cache per (algo, seed) (fixes E9)
        ev = DseEvaluator(
            base_arch=base_arch,
            pool=pool,
            nn_layers=nn_layers,
            cost_weights=cost_weights,
            shared_cache=None,
            max_layers=None,
        )
        session_file: Path | None = None
        client: LLMClient | None = None
        llm_mode: str = "none"
        llm_model: str | None = None

        if algo in ("BlackBox-LLM", "LLM-Trace-Hybrid"):
            session_file = sessions_dir / f"{workload_slug}_{algo}_seed{seed}.jsonl"
            if not use_replay and session_file.exists():
                session_file.unlink()
            client = LLMClient(
                offline_mode=use_replay,
                replay_cache_path=replay_cache_path if use_replay else None,
                session_log_path=session_file,
            )
            if not client.can_query:
                raise RuntimeError(
                    f"{algo} requires live LLM env vars (HETEROBUS_LLM_BASE_URL, HETEROBUS_LLM_API_KEY, HETEROBUS_LLM_MODEL) or verified replay cache."
                )
            llm_mode = client.mode
            llm_model = client.model

        t0 = time.perf_counter()
        if algo == "Sobol":
            recs = run_sobol_explorer(ev, budget=budget, seed=seed)
        elif algo == "NSGA-II":
            recs = run_nsga2_explorer(ev, budget=budget, seed=seed)
        elif algo == "MOTPE":
            recs = run_motpe_explorer(ev, budget=budget, seed=seed)
        elif algo == "BoTorch-qNEHVI":
            recs = run_botorch_qnehvi_explorer(ev, budget=budget, seed=seed)
        elif algo == "BlackBox-LLM":
            assert client is not None
            recs = run_blackbox_llm_dse(
                ev,
                budget=budget,
                seed=seed,
                warmstart_rounds=12,
                llm_client=client,
                workload_label=workload_slug,
                batch_size=4,
            )
        elif algo == "Rule-Trace-Hybrid":
            recs = run_trace_guided_hybrid_dse(
                ev, budget=budget, seed=seed, warmstart_rounds=12, llm_client=None, workload_label=workload_slug
            )
        elif algo == "LLM-Trace-Hybrid":
            assert client is not None
            recs = run_trace_guided_hybrid_dse(
                ev,
                budget=budget,
                seed=seed,
                warmstart_rounds=12,
                llm_client=client,
                workload_label=workload_slug,
                batch_size=4,
            )
        else:
            raise ValueError(algo)
        t1 = time.perf_counter()

        tel = client.telemetry_summary() if client is not None else None
        local_replay: dict[str, dict[str, Any]] = {}
        if session_file is not None and session_file.exists():
            for line in session_file.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                local_replay[row["key"]] = {
                    "source": "live",
                    "api_model_id": row["api_model_id"],
                    "recorded_at": row["recorded_at"],
                    "request_sha256": row["request_sha256"],
                    "raw_response": row["raw_response"],
                    "usage": row["usage"],
                    "latency_ms": row["latency_ms"],
                }

        man = build_run_manifest(
            project_root=root,
            worker_path=worker_path,
            config_obj={"workload": workload_slug, "budget": budget, "arch": base_arch.model_dump()},
            workload=workload_slug,
            seed=seed,
            algo=algo,
            algo_params={
                "budget": budget,
                "warmstart_rounds": 12 if "Hybrid" in algo or algo == "BlackBox-LLM" else None,
                "batch_size": 4 if algo in ("BlackBox-LLM", "LLM-Trace-Hybrid") else None,
            },
            wall_s=t1 - t0,
            sim_wall_s=ev.sim_wall_s,
            llm_mode=llm_mode,  # type: ignore[arg-type]
            llm_model=llm_model,
            llm_session=str(session_file.relative_to(root)) if session_file else None,
        ).to_dict()
        return recs, (t1 - t0), ev.sim_wall_s, tel, man, local_replay

    def _serialize_rec(r: EvalRecord) -> dict[str, Any]:
        return r.to_summary_dict()

    def _deserialize_rec(d: dict[str, Any]) -> EvalRecord:
        dp = DesignPoint(
            topology=str(d["topology"]),
            arbiter=str(d["arbiter"]),
            bus_width_bits=int(d["bus_width_bits"]),
            bus_freq_mhz=float(d["bus_freq_mhz"]),
            max_burst_beats=int(d["max_burst_beats"]),
            ingress_fifo_depth=int(d["ingress_fifo_depth"]),
            cim_num_macros=int(d["cim_num_macros"]),
            split_rw_channels=bool(d["split_rw_channels"]),
        )
        return EvalRecord(
            eval_idx=int(d["eval_idx"]),
            design=dp,
            feasible=bool(d["feasible"]),
            pruned_by_f0=bool(d["pruned_by_f0"]),
            throughput_gbps=float(d["throughput_gbps"]),
            normalized_cost=float(d["normalized_cost"]),
            cpu_p99_ns=float(d["cpu_p99_ns"]),
            bus_utilization=float(d["bus_utilization"]),
            cim_weight_reload_ratio=float(d["cim_weight_reload_ratio"]),
            jains_fairness=float(d["jains_fairness"]),
            result=None,
        )

    for algo in ALGORITHMS:
        ckpt_file = ckpt_dir / f".ckpt_{workload_slug}_{algo}.json"
        if algo not in target_algos and ckpt_file.exists():
            ck = json.loads(ckpt_file.read_text(encoding="utf-8"))
            wall_times_s[algo] = [float(x) for x in ck["wall_times_s"]]
            sim_times_s[algo] = [float(x) for x in ck["sim_times_s"]]
            llm_calls[algo] = int(ck["llm_calls"])
            llm_tokens[algo] = int(ck["llm_tokens"])
            llm_prompt_tokens[algo] = int(ck.get("llm_prompt_tokens", 0))
            llm_cached_tokens[algo] = int(ck.get("llm_cached_tokens", 0))
            llm_reasoning_tokens[algo] = int(ck.get("llm_reasoning_tokens", 0))
            llm_lat_ms[algo] = float(ck["llm_lat_ms"])
            for m in ck.get("api_models_seen", []):
                api_models_seen.add(str(m))
            manifests.extend(ck["manifests"])
            merged_replay.update(ck["replay"])
            for seed_recs in ck["records"]:
                recs_d = [_deserialize_rec(x) for x in seed_recs]
                raw_records[algo].append(recs_d)
                all_records[algo].extend(recs_d)
                pooled.extend(recs_d)
            continue

        if algo not in target_algos:
            continue

        algo_t0 = time.perf_counter()
        if algo in ("BlackBox-LLM", "LLM-Trace-Hybrid") and not use_replay:
            with ThreadPoolExecutor(max_workers=min(4, len(seeds))) as ex:
                results = list(ex.map(lambda s: _run_single(algo, s), seeds))
        elif algo == "BoTorch-qNEHVI":
            results = [_run_single(algo, s) for s in seeds]
        else:
            with ThreadPoolExecutor(max_workers=min(2, max(1, len(seeds)))) as ex:
                results = list(ex.map(lambda s: _run_single(algo, s), seeds))

        algo_mans: list[dict[str, Any]] = []
        algo_rep: dict[str, dict[str, Any]] = {}
        algo_models: list[str] = []
        for recs, w_s, s_s, tel, man, l_rep in results:
            wall_times_s[algo].append(w_s)
            sim_times_s[algo].append(s_s)
            raw_records[algo].append(recs)
            all_records[algo].extend(recs)
            pooled.extend(recs)
            manifests.append(man)
            algo_mans.append(man)
            merged_replay.update(l_rep)
            algo_rep.update(l_rep)
            if tel is not None:
                llm_calls[algo] += int(tel["total_calls"])
                llm_tokens[algo] += int(tel["total_tokens"])
                llm_prompt_tokens[algo] += int(tel.get("total_prompt_tokens", 0))
                llm_cached_tokens[algo] += int(tel.get("total_cached_prompt_tokens", 0))
                llm_reasoning_tokens[algo] += int(tel.get("total_reasoning_tokens", 0))
                llm_lat_ms[algo] += float(tel["total_latency_ms"])
                for m in tel.get("api_models_seen", []):
                    api_models_seen.add(str(m))
                    algo_models.append(str(m))

        ckpt_file.write_text(
            json.dumps(
                {
                    "wall_times_s": wall_times_s[algo],
                    "sim_times_s": sim_times_s[algo],
                    "llm_calls": llm_calls[algo],
                    "llm_tokens": llm_tokens[algo],
                    "llm_prompt_tokens": llm_prompt_tokens[algo],
                    "llm_cached_tokens": llm_cached_tokens[algo],
                    "llm_reasoning_tokens": llm_reasoning_tokens[algo],
                    "llm_lat_ms": llm_lat_ms[algo],
                    "api_models_seen": sorted(set(algo_models)),
                    "manifests": algo_mans,
                    "replay": algo_rep,
                    "records": [[_serialize_rec(r) for r in recs] for recs in raw_records[algo]],
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        print(
            f"[Dual-DSE] {workload_slug} {algo}: {len(seeds)} seeds done in {time.perf_counter() - algo_t0:.1f}s",
            flush=True,
        )

    missing_algos = [a for a in ALGORITHMS if not raw_records[a]]
    if missing_algos:
        print(f"[Dual-DSE] Checkpointed {sorted(target_algos)} for {workload_slug}; awaiting {missing_algos}", flush=True)
        return {"partial": True, "missing": missing_algos}, CampaignSummary(
            algorithms=[], seeds=seeds, budget=budget, hv_curves={}, final_hvs={}, p_values_vs_hybrid={},
            primary_hybrid_name="LLM-Trace-Hybrid", all_records={}, pareto_records=[], knee_point=None,
        ), manifests, merged_replay

    # Clean temporary checkpoints once all 7 algorithms are assembled
    for algo in ALGORITHMS:
        p = ckpt_dir / f".ckpt_{workload_slug}_{algo}.json"
        if p.exists():
            p.unlink()

    # Freeze normalization bounds across ALL evaluations in this workload campaign (fixes E8)
    frozen_bounds = compute_frozen_bounds(pooled)
    hv_curves: dict[str, list[list[float]]] = {a: [] for a in ALGORITHMS}
    final_hvs: dict[str, list[float]] = {a: [] for a in ALGORITHMS}
    for algo in ALGORITHMS:
        for recs in raw_records[algo]:
            curve = hypervolume_convergence_curve(recs, bounds=frozen_bounds)
            while len(curve) < budget:
                curve.append(curve[-1] if curve else 0.0)
            hv_curves[algo].append(curve[:budget])
            final_hvs[algo].append(compute_hypervolume(recs, bounds=frozen_bounds))

    hyb = final_hvs["LLM-Trace-Hybrid"]
    p_values: dict[str, float] = {}
    a12_vals: dict[str, float] = {}
    for algo, vals in final_hvs.items():
        if algo == "LLM-Trace-Hybrid":
            continue
        _, pval = wilcoxon_ranksum_test(hyb, vals)
        p_values[algo] = float(pval)
        a12_vals[algo] = float(vargha_delaney_a12(hyb, vals))
    holm_p = holm_bonferroni_adjust(p_values)

    pf = pareto_front(pooled, bounds=frozen_bounds)
    knee = select_knee_point_topsis(pf, bounds=frozen_bounds)

    camp = CampaignSummary(
        algorithms=ALGORITHMS,
        seeds=seeds,
        budget=budget,
        hv_curves=hv_curves,
        final_hvs=final_hvs,
        p_values_vs_hybrid=p_values,
        primary_hybrid_name="LLM-Trace-Hybrid",
        all_records=all_records,
        pareto_records=pf,
        knee_point=knee,
        frozen_bounds=frozen_bounds,
        holm_p_values_vs_hybrid=holm_p,
        a12_vs_hybrid=a12_vals,
        wall_times_s=wall_times_s,
        sim_times_s=sim_times_s,
    )

    summary_dict = {
        "workload": workload_label,
        "budget": budget,
        "seeds": seeds,
        "primary_hybrid_algorithm": "LLM-Trace-Hybrid",
        "api_models_seen": sorted(api_models_seen),
        "frozen_bounds": frozen_bounds.to_dict(),
        "final_hv_stats": {
            algo: {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals)),
                "values": vals,
            }
            for algo, vals in final_hvs.items()
        },
        "wilcoxon_p_values_llm_hybrid_greater_than": p_values,
        "holm_adjusted_p_values": holm_p,
        "vargha_delaney_a12": a12_vals,
        "cost_ledger": {
            algo: {
                "mean_total_wall_s": round(float(np.mean(wall_times_s[algo])), 3),
                "mean_sim_wall_s": round(float(np.mean(sim_times_s[algo])), 3),
                "mean_opt_overhead_s": round(
                    max(0.0, float(np.mean(wall_times_s[algo]) - np.mean(sim_times_s[algo]))), 3
                ),
                "llm_calls_per_seed": round(llm_calls[algo] / len(seeds), 1),
                "llm_tokens_per_seed": round(llm_tokens[algo] / len(seeds), 1),
                "llm_cached_prompt_tokens_per_seed": round(llm_cached_tokens[algo] / len(seeds), 1),
                "llm_reasoning_tokens_per_seed": round(llm_reasoning_tokens[algo] / len(seeds), 1),
                "prompt_cache_hit_rate": (
                    round(llm_cached_tokens[algo] / llm_prompt_tokens[algo], 4)
                    if llm_prompt_tokens[algo] > 0
                    else 0.0
                ),
                "mean_llm_latency_ms_per_seed": round(llm_lat_ms[algo] / len(seeds), 1),
            }
            for algo in ALGORITHMS
        },
        "hv_curves": hv_curves,
        "pareto_count": len(pf),
        "knee_point": knee.to_summary_dict() if knee else None,
        "eval_records": {
            algo: [[r.to_summary_dict() for r in recs] for recs in raw_records[algo]]
            for algo in ALGORITHMS
        },
    }
    return summary_dict, camp, manifests, merged_replay


def _plot_dual_panel_fig8(
    llm_res: dict[str, Any],
    vis_res: dict[str, Any],
    out_dir: Path,
) -> None:
    colors = {
        "Sobol": "#7f7f7f",
        "NSGA-II": "#ff7f0e",
        "MOTPE": "#2ca02c",
        "BoTorch-qNEHVI": "#1f77b4",
        "BlackBox-LLM": "#9467bd",
        "Rule-Trace-Hybrid": "#8c564b",
        "LLM-Trace-Hybrid": "#d62728",
    }
    n_seeds = len(llm_res["seeds"])
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.4), dpi=300, sharey=False)
    for ax, res, title in [
        (axes[0], llm_res, f"(a) Edge-LLM Decode (TinyLlama Full, {n_seeds} Seeds)"),
        (axes[1], vis_res, f"(b) Edge-Vision CNN (ResNet-18 Full, {n_seeds} Seeds)"),
    ]:
        xs = np.arange(1, res["budget"] + 1)
        for algo in ALGORITHMS:
            mat = np.array(res["hv_curves"][algo], dtype=float)
            mean = mat.mean(axis=0)
            std = mat.std(axis=0)
            c = colors[algo]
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
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(out_dir / f"fig8_hv_convergence_ablation.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workload", choices=["llm", "vision", "merge", "all"], required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33, 44, 55, 66, 77, 88, 99, 101])
    parser.add_argument("--budget", type=int, default=40)
    parser.add_argument("--replay", action="store_true", help="Replay previously recorded live LLM cache only.")
    parser.add_argument("--algos", nargs="+", default=None, help="Optional subset of algorithms to execute and checkpoint.")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    worker_path = find_worker_binary(root)
    cache_path = root / "configs" / "llm_replay_cache.json"
    sessions_dir = root / "results" / "llm_sessions"
    runs_dir = root / "results" / "runs"
    fig_dir = root / "results" / "figures"
    runs_dir.mkdir(parents=True, exist_ok=True)
    sessions_dir.mkdir(parents=True, exist_ok=True)

    use_replay = args.replay or (os.environ.get("HETEROBUS_LLM_MODE", "").strip().lower() == "replay")
    cost_weights = load_cost_weights(root / "configs" / "calibration" / "default_cost_weights.yaml")

    def _update_replay_cache(new_entries: dict[str, dict[str, Any]]) -> None:
        if not new_entries:
            return
        existing: dict[str, Any] = {}
        if cache_path.exists():
            existing = json.loads(cache_path.read_text(encoding="utf-8"))
        existing.update(new_entries)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(existing, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if args.workload in ("llm", "all"):
        raw_llm = yaml.safe_load((root / "configs" / "templates" / "03_edge_llm_decode" / "template.yaml").read_text(encoding="utf-8"))
        arch_llm = ArchitectureSpec.model_validate(raw_llm["architecture"])
        layers_llm = load_nn_layers(root / raw_llm["nn_layers_file"])
        with PersistentSystemCPool(num_workers=4, binary_path=worker_path) as pool:
            llm_res, llm_camp, llm_mans, llm_rep = _run_workload_campaign(
                root, worker_path, "edge_llm_decode", "Edge-LLM Decode (TinyLlama)",
                arch_llm, layers_llm, cost_weights, pool, cache_path, sessions_dir,
                args.seeds, args.budget, use_replay, selected_algos=args.algos,
            )
        _update_replay_cache(llm_rep)
        if not llm_res.get("partial"):
            plot_fig7_pareto_topsis(llm_camp, fig_dir)
            (root / "results" / "_dse_llm_raw.json").write_text(json.dumps(llm_res, indent=2, ensure_ascii=False), encoding="utf-8")
            (runs_dir / "edge_llm_decode_manifests.json").write_text(json.dumps(llm_mans, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            print(f"[Dual-DSE] Edge-LLM complete! Pareto={llm_res['pareto_count']}, Knee={llm_res['knee_point']}")
            for a in ALGORITHMS:
                st = llm_res["final_hv_stats"][a]
                print(f"  LLM {a:18s}: HV={st['mean']:.4f} ± {st['std']:.4f}")

    if args.workload in ("vision", "all"):
        raw_vis = yaml.safe_load((root / "configs" / "templates" / "02_edge_vision_resnet" / "template.yaml").read_text(encoding="utf-8"))
        arch_vis = ArchitectureSpec.model_validate(raw_vis["architecture"])
        layers_vis = load_nn_layers(root / raw_vis["nn_layers_file"])
        with PersistentSystemCPool(num_workers=4, binary_path=worker_path) as pool:
            vis_res, _, vis_mans, vis_rep = _run_workload_campaign(
                root, worker_path, "edge_vision_resnet18", "Edge-Vision CNN (ResNet-18)",
                arch_vis, layers_vis, cost_weights, pool, cache_path, sessions_dir,
                args.seeds, args.budget, use_replay, selected_algos=args.algos,
            )
        _update_replay_cache(vis_rep)
        if not vis_res.get("partial"):
            (root / "results" / "_dse_vision_raw.json").write_text(json.dumps(vis_res, indent=2, ensure_ascii=False), encoding="utf-8")
            (runs_dir / "edge_vision_resnet18_manifests.json").write_text(json.dumps(vis_mans, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            print(f"[Dual-DSE] Edge-Vision complete! Pareto={vis_res['pareto_count']}, Knee={vis_res['knee_point']}")
            for a in ALGORITHMS:
                st = vis_res["final_hv_stats"][a]
                print(f"  VIS {a:18s}: HV={st['mean']:.4f} ± {st['std']:.4f}")

    if args.workload in ("merge", "all"):
        llm_res = json.loads((root / "results" / "_dse_llm_raw.json").read_text(encoding="utf-8"))
        vis_res = json.loads((root / "results" / "_dse_vision_raw.json").read_text(encoding="utf-8"))
        _plot_dual_panel_fig8(llm_res, vis_res, fig_dir)

        def _clean(d: dict[str, Any]) -> dict[str, Any]:
            return {k: v for k, v in d.items() if k not in ("hv_curves", "eval_records")}

        dual_summary = {
            "llm_execution_mode": "replay" if use_replay else "live",
            "api_models_seen": sorted(set(llm_res.get("api_models_seen", []) + vis_res.get("api_models_seen", []))),
            "replay_cache_file": "configs/llm_replay_cache.json",
            "edge_llm_decode": _clean(llm_res),
            "edge_vision_resnet18": _clean(vis_res),
        }
        (root / "results" / "dse_dual_workload_summary.json").write_text(
            json.dumps(dual_summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        (root / "results" / "dse_campaign_summary.json").write_text(
            json.dumps(_clean(llm_res), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print("[Dual-DSE] Merged & plotted dual-panel Fig 8 successfully!")


if __name__ == "__main__":
    main()
