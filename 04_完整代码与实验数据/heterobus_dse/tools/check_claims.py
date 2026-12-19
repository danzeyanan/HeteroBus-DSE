#!/usr/bin/env python3
"""Verify all experimental claims & artifacts trace directly to live runs, manifests, and SHA-256 replay entries."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
SESSIONS_ROOT = (RESULTS / "llm_sessions").resolve()


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _verify_dual_dse(summary_path: Path) -> None:
    _require(summary_path.is_file(), f"Missing {summary_path}")
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    models = data.get("api_models_seen", [])
    _require(bool(models), "dual summary missing api_models_seen")
    print(f"[check_claims] Dual DSE api_models_seen = {models}")

    for wl in ("edge_llm_decode", "edge_vision_resnet18"):
        blk = data[wl]
        seeds = blk["seeds"]
        _require(len(seeds) >= 5, f"{wl} has fewer than 5 seeds")
        manifest_path = RESULTS / "runs" / f"{wl}_manifests.json"
        _require(manifest_path.is_file(), f"Missing manifest {manifest_path}")
        manifests = json.loads(manifest_path.read_text(encoding="utf-8"))
        _require(
            len(manifests) == len(blk["final_hv_stats"]) * len(seeds),
            f"Manifest count mismatch for {wl}",
        )
        for m in manifests:
            _require(m["schema_version"] == 2, f"Unexpected schema_version in manifest: {m}")
            _require(m["sim_wall_s"] > 0.0, f"Non-positive sim_wall_s in manifest: {m}")
            if m["algo"] in ("BlackBox-LLM", "LLM-Trace-Hybrid"):
                _require(m["llm_mode"] in ("live", "replay"), f"Invalid llm_mode in manifest: {m}")
                raw_sess = str(m["llm_session"])
                sess_p = (ROOT / raw_sess).resolve()
                _require(
                    sess_p.is_relative_to(SESSIONS_ROOT),
                    f"LLM session path escapes llm_sessions directory: {raw_sess}",
                )
                _require(sess_p.is_file(), f"Missing LLM session log {sess_p}")

        # Ensure sim_wall_s is NOT identical constant across algorithms
        sim_times = [blk["cost_ledger"][a]["mean_sim_wall_s"] for a in blk["final_hv_stats"]]
        _require(len(set(sim_times)) > 1, f"{wl} sim_wall_s looks constant: {sim_times}")
        for a in ("BlackBox-LLM", "LLM-Trace-Hybrid"):
            _require(blk["cost_ledger"][a]["llm_calls_per_seed"] >= 1.0, f"{wl} {a} missing LLM calls")
            _require(blk["cost_ledger"][a]["llm_tokens_per_seed"] > 0.0, f"{wl} {a} missing LLM tokens")
        print(
            f"[check_claims] {wl}: {len(seeds)} seeds, {len(manifests)} manifests verified; "
            f"LLM-Trace-Hybrid HV={blk['final_hv_stats']['LLM-Trace-Hybrid']['mean']:.4f}"
        )


def _verify_nl2template(report_path: Path) -> None:
    _require(report_path.is_file(), f"Missing {report_path}")
    rep = json.loads(report_path.read_text(encoding="utf-8"))
    _require(rep["total_cases"] >= 50, f"Expected >=50 NL2Template cases, got {rep['total_cases']}")
    _require(bool(rep.get("api_models_seen")), "NL2Template missing api_models_seen")
    _require(rep["telemetry"]["total_tokens"] > 0, "NL2Template missing telemetry tokens")
    for c in rep["cases"]:
        _require(c["source"] != "rule_parser", f"Case {c['id']} fell back to rule_parser")
    print(
        f"[check_claims] NL2Template: {rep['total_cases']} cases, models={rep['api_models_seen']}, "
        f"Pass@1={rep['pass_at_1_count']}/{rep['total_cases']}, "
        f"Pass@3={rep['pass_at_3_count']}/{rep['total_cases']}, Failed={rep['failed_count']}"
    )


def _verify_replay_cache(cache_path: Path) -> None:
    _require(cache_path.is_file(), f"Missing {cache_path}")
    raw = json.loads(cache_path.read_text(encoding="utf-8"))
    _require(len(raw) > 0, "Replay cache is empty")
    for k, v in raw.items():
        _require(v.get("source") == "live", f"Non-live entry in replay cache: {k}")
        _require(bool(v.get("api_model_id")), f"Missing api_model_id: {k}")
        _require(len(str(v.get("request_sha256", ""))) == 64, f"Missing SHA-256: {k}")
    print(f"[check_claims] Replay cache: {len(raw)} strictly live-recorded SHA-256 entries verified.")


def _verify_figures_and_sqlite() -> None:
    fig_dir = RESULTS / "figures"
    for i in range(1, 9):
        for ext in ("png", "pdf", "svg"):
            matches = list(fig_dir.glob(f"fig{i}_*.{ext}"))
            _require(bool(matches), f"Missing fig{i}_*.{ext} in {fig_dir}")
    db_path = RESULTS / "dse_campaign.sqlite"
    _require(db_path.is_file(), f"Missing {db_path}")
    con = sqlite3.connect(str(db_path))
    try:
        cnt = con.execute("SELECT COUNT(*) FROM dse_evals").fetchone()[0]
    finally:
        con.close()
    _require(cnt > 0, "dse_campaign.sqlite has 0 rows")
    print(f"[check_claims] Figures 1-8 (PNG/PDF/SVG) & SQLite ({cnt} rows) verified.")


def main() -> int:
    try:
        _verify_dual_dse(RESULTS / "dse_dual_workload_summary.json")
        _verify_nl2template(RESULTS / "nl2template_benchmark_report.json")
        _verify_replay_cache(ROOT / "configs" / "llm_replay_cache.json")
        _verify_figures_and_sqlite()
    except ValueError as exc:
        print(f"[check_claims] FAIL: {exc}")
        return 1
    print("ALL CLAIMS & PROVENANCE CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
