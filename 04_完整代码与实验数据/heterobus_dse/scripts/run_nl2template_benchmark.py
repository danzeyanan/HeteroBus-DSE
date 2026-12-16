"""Run the 50-Case Stratified NL2Template Benchmark Live with LLM + SystemC AT Smoke Verification."""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import yaml
from heterobus.ai.llm_client import LLMClient
from heterobus.ai.nl2template import NL2TemplateCompiler
from heterobus.engine_client.systemc_pool import PersistentSystemCPool, find_worker_binary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--replay", action="store_true", help="Replay previously recorded live LLM calls only.")
    parser.add_argument(
        "--benchmark",
        type=Path,
        default=None,
        help="Optional benchmark YAML path (defaults to configs/benchmarks/nl2template_50cases.yaml).",
    )
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    bench_path = args.benchmark or (root / "configs" / "benchmarks" / "nl2template_50cases.yaml")
    cache_path = root / "configs" / "llm_replay_cache.json"
    sessions_dir = root / "results" / "llm_sessions"
    out_report = root / "results" / "nl2template_benchmark_report.json"

    cases = yaml.safe_load(bench_path.read_text(encoding="utf-8"))["cases"]
    use_replay = args.replay or (os.environ.get("HETEROBUS_LLM_MODE", "").strip().lower() == "replay")

    worker_path = find_worker_binary(root)
    sessions_dir.mkdir(parents=True, exist_ok=True)
    nl_session_path = sessions_dir / "nl2template_50cases.jsonl"
    if not use_replay and nl_session_path.exists():
        nl_session_path.unlink()

    def _run_case(case: dict[str, Any], pool: PersistentSystemCPool) -> tuple[dict[str, Any], dict[str, Any], dict[str, dict[str, Any]]]:
        cid = str(case["id"])
        cat = str(case["category"])
        prompt = str(case["prompt"])
        case_session = sessions_dir / f"nl_{cid}.jsonl"
        if not use_replay and case_session.exists():
            case_session.unlink()

        client = LLMClient(
            offline_mode=use_replay,
            replay_cache_path=cache_path if use_replay else None,
            session_log_path=case_session,
        )
        if not client.can_query:
            raise RuntimeError(
                "NL2Template benchmark requires live LLM env vars or verified replay cache."
            )
        compiler = NL2TemplateCompiler(llm_client=client)
        res = compiler.compile(prompt, pool=pool, max_repairs=2, allow_rule_fallback=False)
        entry = {
            "id": cid,
            "category": cat,
            "expected_violation": case.get("expected_violation", "none"),
            "source": res.source,
            "validation_passed": res.validation_passed,
            "repair_rounds": res.repair_rounds,
            "smoke_sim_ok": res.smoke_sim_ok,
            "topology": res.request.architecture.topology if res.request else None,
            "arbiter": res.request.architecture.arbiter if res.request else None,
            "bus_width_bits": res.request.architecture.bus_width_bits if res.request else None,
            "guardrail_log": res.guardrail_log,
        }
        tel = client.telemetry_summary()
        local_rep: dict[str, dict[str, Any]] = {}
        if case_session.exists():
            for line in case_session.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                local_rep[row["key"]] = {
                    "source": "live",
                    "api_model_id": row["api_model_id"],
                    "recorded_at": row["recorded_at"],
                    "request_sha256": row["request_sha256"],
                    "raw_response": row["raw_response"],
                    "usage": row["usage"],
                    "latency_ms": row["latency_ms"],
                }
        return entry, tel, local_rep

    results_list: list[dict[str, Any]] = []
    pass_at_1 = 0
    pass_at_3 = 0
    total_repairs = 0
    failed_count = 0
    cat_stats: dict[str, dict[str, int]] = {}
    tot_calls = 0
    tot_p_tok = 0
    tot_c_tok = 0
    tot_cached_tok = 0
    tot_reason_tok = 0
    tot_lat_ms = 0.0
    api_models: set[str] = set()
    merged_replay: dict[str, dict[str, Any]] = {}

    with PersistentSystemCPool(num_workers=4, binary_path=worker_path) as pool:
        if use_replay:
            outputs = [_run_case(c, pool) for c in cases]
        else:
            with ThreadPoolExecutor(max_workers=4) as ex:
                outputs = list(ex.map(lambda c: _run_case(c, pool), cases))

    for entry, tel, l_rep in outputs:
        cat = str(entry["category"])
        cat_stats.setdefault(cat, {"total": 0, "pass_at_1": 0, "pass_at_3": 0, "failed": 0, "repairs": 0})
        cat_stats[cat]["total"] += 1
        ok = bool(entry["smoke_sim_ok"]) and bool(entry["validation_passed"])
        rr = int(entry["repair_rounds"])
        if ok and rr == 0:
            pass_at_1 += 1
            cat_stats[cat]["pass_at_1"] += 1
        if ok and rr <= 2:
            pass_at_3 += 1
            cat_stats[cat]["pass_at_3"] += 1
        if not ok:
            failed_count += 1
            cat_stats[cat]["failed"] += 1
        total_repairs += rr
        cat_stats[cat]["repairs"] += rr
        results_list.append(entry)

        tot_calls += int(tel["total_calls"])
        tot_p_tok += int(tel["total_prompt_tokens"])
        tot_c_tok += int(tel["total_completion_tokens"])
        tot_cached_tok += int(tel.get("total_cached_prompt_tokens", 0))
        tot_reason_tok += int(tel.get("total_reasoning_tokens", 0))
        tot_lat_ms += float(tel["total_latency_ms"])
        for m in tel.get("api_models_seen", []):
            api_models.add(str(m))
        merged_replay.update(l_rep)

    if merged_replay:
        existing_cache: dict[str, Any] = {}
        if cache_path.exists():
            existing_cache = json.loads(cache_path.read_text(encoding="utf-8"))
        existing_cache.update(merged_replay)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(existing_cache, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    n = len(cases)
    hit_rate = round(tot_cached_tok / tot_p_tok, 4) if tot_p_tok > 0 else 0.0
    report = {
        "benchmark_name": f"NL2Template-{n}-Stratified-Benchmark",
        "benchmark_file": str(bench_path.relative_to(root)),
        "llm_mode": "replay" if use_replay else "live",
        "api_models_seen": sorted(api_models),
        "total_cases": n,
        "pass_at_1_count": pass_at_1,
        "pass_at_1_rate": round(pass_at_1 / n, 4),
        "pass_at_3_count": pass_at_3,
        "pass_at_3_rate": round(pass_at_3 / n, 4),
        "failed_count": failed_count,
        "avg_repair_rounds": round(total_repairs / n, 3),
        "category_breakdown": cat_stats,
        "telemetry": {
            "mode": "replay" if use_replay else "live",
            "api_models_seen": sorted(api_models),
            "total_calls": tot_calls,
            "total_prompt_tokens": tot_p_tok,
            "total_completion_tokens": tot_c_tok,
            "total_tokens": tot_p_tok + tot_c_tok,
            "total_cached_prompt_tokens": tot_cached_tok,
            "prompt_cache_hit_rate": hit_rate,
            "total_reasoning_tokens": tot_reason_tok,
            "total_latency_ms": round(tot_lat_ms, 2),
        },
        "cases": results_list,
    }
    out_report.parent.mkdir(parents=True, exist_ok=True)
    out_report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"[NL2Template Benchmark] Total={n}, Pass@1={pass_at_1}/{n} ({pass_at_1/n*100:.1f}%), "
        f"Pass@3={pass_at_3}/{n} ({pass_at_3/n*100:.1f}%), Failed={failed_count}, "
        f"AvgRepairs={total_repairs/n:.2f}, Tokens={tot_p_tok + tot_c_tok}, "
        f"CacheHit={hit_rate * 100:.1f}%, ReasoningTokens={tot_reason_tok}"
    )


if __name__ == "__main__":
    main()
