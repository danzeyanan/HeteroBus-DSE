"""Dual-Workload 7-Algorithm 10-Seed DSE Ablation with LLM Sessions, Cost Ledger & Manifests."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from heterobus.ai.llm_client import LLMClient
from heterobus.analytical.cost_proxy import load_cost_weights
from heterobus.dse.campaign import CampaignSummary, dispatch_algorithm, summarize_campaign
from heterobus.dse.space import DseEvaluator, EvalRecord
from heterobus.engine_client.systemc_pool import PersistentSystemCPool, find_worker_binary
from heterobus.experiments.manifest import build_run_manifest
from heterobus.schemas.architecture import ArchitectureSpec
from heterobus.viz.plots import plot_fig7_pareto_topsis, plot_fig8_dual_workload_ablation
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
    manifests: list[dict[str, Any]] = []
    merged_replay: dict[str, dict[str, Any]] = {}
    ckpt_dir = root / "results" / "runs"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    target_algos = set(selected_algos or ALGORITHMS)

    def _run_single(
        algo: str, seed: int
    ) -> tuple[list[EvalRecord], float, float, dict[str, Any] | None, dict[str, Any], dict[str, dict[str, Any]]]:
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
        recs = dispatch_algorithm(
            algo,
            ev,
            budget=budget,
            seed=seed,
            llm_client=client,
            workload_label=workload_slug,
            warmstart_rounds=12,
            batch_size=4,
        )
        t1 = time.perf_counter()

        tel = client.telemetry_summary() if client is not None else None
        local_replay = (
            LLMClient.session_jsonl_to_replay_entries(session_file)
            if session_file is not None
            else {}
        )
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
                raw_records[algo].append([EvalRecord.from_summary_dict(x) for x in seed_recs])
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

        tmp_ckpt: Path | None = None
        ckpt_payload = json.dumps(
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
                "records": [[r.to_summary_dict() for r in recs] for recs in raw_records[algo]],
            },
            ensure_ascii=False,
        )
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=ckpt_dir, prefix=f".{ckpt_file.name}.", suffix=".tmp", delete=False
            ) as tmp:
                tmp_ckpt = Path(tmp.name)
                tmp.write(ckpt_payload)
                tmp.flush()
            os.replace(tmp_ckpt, ckpt_file)
            tmp_ckpt = None
        finally:
            if tmp_ckpt is not None and tmp_ckpt.exists():
                tmp_ckpt.unlink(missing_ok=True)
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

    for algo in ALGORITHMS:
        p = ckpt_dir / f".ckpt_{workload_slug}_{algo}.json"
        if p.exists():
            p.unlink()

    camp = summarize_campaign(
        algorithms=ALGORITHMS,
        seeds=seeds,
        budget=budget,
        raw_records=raw_records,
        wall_times_s=wall_times_s,
        sim_times_s=sim_times_s,
    )
    assert camp.frozen_bounds is not None

    summary_dict = {
        "workload": workload_label,
        "budget": budget,
        "seeds": seeds,
        "primary_hybrid_algorithm": "LLM-Trace-Hybrid",
        "api_models_seen": sorted(api_models_seen),
        "frozen_bounds": camp.frozen_bounds.to_dict(),
        "final_hv_stats": {
            algo: {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals)),
                "values": vals,
            }
            for algo, vals in camp.final_hvs.items()
        },
        "wilcoxon_p_values_llm_hybrid_greater_than": camp.p_values_vs_hybrid,
        "holm_adjusted_p_values": camp.holm_p_values_vs_hybrid,
        "vargha_delaney_a12": camp.a12_vs_hybrid,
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
        "hv_curves": camp.hv_curves,
        "pareto_count": len(camp.pareto_records),
        "knee_point": camp.knee_point.to_summary_dict() if camp.knee_point else None,
        "eval_records": {
            algo: [[r.to_summary_dict() for r in recs] for recs in raw_records[algo]]
            for algo in ALGORITHMS
        },
    }
    return summary_dict, camp, manifests, merged_replay


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workload", choices=["llm", "vision", "merge", "all"], required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33, 44, 55, 66, 77, 88, 99, 101])
    parser.add_argument("--budget", type=int, default=40)
    parser.add_argument("--replay", action="store_true", help="Replay previously recorded live LLM cache only.")
    parser.add_argument("--algos", nargs="+", default=None, help="Optional subset of algorithms to execute and checkpoint.")
    args = parser.parse_args()
    if args.budget < 1:
        raise ValueError(f"--budget must be >= 1, got {args.budget}")
    if not args.seeds:
        raise ValueError("--seeds must be non-empty")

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
        LLMClient.merge_replay_cache(cache_path, new_entries)

    if args.workload in ("llm", "all"):
        raw_llm = yaml.safe_load((root / "configs" / "templates" / "03_edge_llm_decode" / "template.yaml").read_text(encoding="utf-8"))
        arch_llm = ArchitectureSpec.model_validate(raw_llm["architecture"])
        layers_llm = load_nn_layers(root / raw_llm["nn_layers_file"])
        with PersistentSystemCPool(binary_path=worker_path) as pool:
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
        with PersistentSystemCPool(binary_path=worker_path) as pool:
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
        plot_fig8_dual_workload_ablation(llm_res, vis_res, fig_dir, algorithms=ALGORITHMS)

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
