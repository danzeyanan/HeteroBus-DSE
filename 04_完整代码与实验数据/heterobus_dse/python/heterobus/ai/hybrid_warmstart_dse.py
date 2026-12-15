"""Trace-Guided & Black-Box LLM Warm-Start + MOTPE Hybrid DSE & Deterministic Rule Baseline."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import optuna

from heterobus.analysis.bottleneck_analyzer import BottleneckDiagnosis, diagnose_bottlenecks
from heterobus.dse.space import (
    ARBITERS,
    BUS_FREQS,
    BUS_WIDTHS,
    CIM_MACROS,
    FIFO_DEPTHS,
    MAX_BURSTS,
    TOPOLOGIES,
    DesignPoint,
    DseEvaluator,
    EvalRecord,
    apply_design_point,
)

from .llm_client import LLMClient

optuna.logging.set_verbosity(optuna.logging.WARNING)

_DESIGN_SPACE_SPEC = (
    f"  topology: {list(TOPOLOGIES)}\n"
    f"  arbiter: {list(ARBITERS)}\n"
    f"  bus_width_bits: {list(BUS_WIDTHS)}\n"
    f"  bus_freq_mhz: {list(BUS_FREQS)}\n"
    f"  max_burst_beats: {list(MAX_BURSTS)}\n"
    f"  ingress_fifo_depth: {list(FIFO_DEPTHS)}\n"
    f"  cim_num_macros: {list(CIM_MACROS)}\n"
    "  split_rw_channels: [false, true]\n"
)

PROPOSER_CRITIC_SYSTEM_PROMPT = (
    "You are an expert SoC interconnect architect performing multi-objective Design Space Exploration "
    "(maximize throughput_gbps, minimize normalized_cost, minimize cpu_p99_ns). "
    "Given the 6-state orthogonal wall-clock bottleneck attribution (compute, arb_wait, bus_xfer, "
    "memory, resp_wait, outstanding_stall) and evaluation history, propose ONE novel DesignPoint JSON "
    "not already in evaluated_keys from:\n"
    + _DESIGN_SPACE_SPEC
    + "Return JSON with those exact 8 keys plus a concise 'reasoning' string."
)

BLACKBOX_LLM_SYSTEM_PROMPT = (
    "You are an optimizer performing black-box multi-objective Design Space Exploration "
    "(maximize throughput_gbps, minimize normalized_cost, minimize cpu_p99_ns). "
    "You are given ONLY previous design points and their scalar objective values (no internal trace diagnostics). "
    "Propose ONE novel DesignPoint JSON not already in evaluated_keys from:\n"
    + _DESIGN_SPACE_SPEC
    + "Return JSON with those exact 8 keys plus a concise 'reasoning' string."
)


def build_proposer_critic_prompt(
    diag: BottleneckDiagnosis,
    history: list[EvalRecord],
    step: int,
    seed: int = 0,
    workload_label: str = "",
) -> str:
    """Build structured JSON prompt summarizing 6-state trace attribution & evaluation history."""
    recent = [
        {
            "topology": r.design.topology,
            "arbiter": r.design.arbiter,
            "bus_width_bits": r.design.bus_width_bits,
            "bus_freq_mhz": r.design.bus_freq_mhz,
            "max_burst_beats": r.design.max_burst_beats,
            "ingress_fifo_depth": r.design.ingress_fifo_depth,
            "cim_num_macros": r.design.cim_num_macros,
            "split_rw_channels": r.design.split_rw_channels,
            "throughput_gbps": round(r.throughput_gbps, 3),
            "normalized_cost": round(r.normalized_cost, 3),
            "cpu_p99_ns": round(r.cpu_p99_ns, 2),
        }
        for r in history[-8:]
    ]
    payload = {
        "workload": workload_label,
        "seed": seed,
        "step": step,
        "latest_diagnosis": {
            "dominant_regime": diag.dominant_regime,
            "six_state_shares": {k: round(v, 4) for k, v in diag.quadrants.items()},
            "bus_utilization": round(diag.bus_utilization, 4),
            "cim_weight_reload_ratio": round(diag.cim_weight_reload_ratio, 4),
            "dram_row_conflict_rate": round(diag.dram_row_conflict_rate, 4),
            "cpu_p99_latency_ns": round(diag.cpu_p99_latency_ns, 2),
            "recommended_actions": diag.recommended_actions,
        },
        "recent_evaluations": recent,
        "evaluated_keys_count": len(history),
    }
    return json.dumps(payload, indent=2, ensure_ascii=False)


def build_blackbox_prompt(
    history: list[EvalRecord],
    step: int,
    seed: int = 0,
    workload_label: str = "",
) -> str:
    """Build scalar-only prompt without internal SystemC trace attribution (for BlackBox-LLM ablation)."""
    recent = [
        {
            "topology": r.design.topology,
            "arbiter": r.design.arbiter,
            "bus_width_bits": r.design.bus_width_bits,
            "bus_freq_mhz": r.design.bus_freq_mhz,
            "max_burst_beats": r.design.max_burst_beats,
            "ingress_fifo_depth": r.design.ingress_fifo_depth,
            "cim_num_macros": r.design.cim_num_macros,
            "split_rw_channels": r.design.split_rw_channels,
            "throughput_gbps": round(r.throughput_gbps, 3),
            "normalized_cost": round(r.normalized_cost, 3),
            "cpu_p99_ns": round(r.cpu_p99_ns, 2),
        }
        for r in history[-8:]
    ]
    payload = {
        "workload": workload_label,
        "seed": seed,
        "step": step,
        "recent_evaluations": recent,
        "evaluated_keys_count": len(history),
    }
    return json.dumps(payload, indent=2, ensure_ascii=False)


def _parse_llm_design_point(raw: dict[str, Any]) -> DesignPoint | None:
    """Validate and snap an LLM JSON proposal into the legal discrete DesignPoint space."""
    try:
        topo = str(raw["topology"])
        arb = str(raw["arbiter"])
        width = int(raw["bus_width_bits"])
        freq = float(raw["bus_freq_mhz"])
        burst = int(raw["max_burst_beats"])
        fifo = int(raw["ingress_fifo_depth"])
        cim = int(raw["cim_num_macros"])
        split_rw = bool(raw["split_rw_channels"])
        if (
            topo not in TOPOLOGIES
            or arb not in ARBITERS
            or width not in BUS_WIDTHS
            or freq not in BUS_FREQS
            or burst not in MAX_BURSTS
            or fifo not in FIFO_DEPTHS
            or cim not in CIM_MACROS
        ):
            return None
        return DesignPoint(
            topology=topo,
            arbiter=arb,
            bus_width_bits=width,
            bus_freq_mhz=freq,
            max_burst_beats=burst,
            ingress_fifo_depth=fifo,
            cim_num_macros=cim,
            split_rw_channels=split_rw,
        )
    except (KeyError, TypeError, ValueError):
        return None


def run_blackbox_1opt_explorer(
    evaluator: DseEvaluator,
    budget: int,
    seed: int = 42,
) -> list[EvalRecord]:
    """Non-LLM baseline: Trace-free Black-Box 1-Opt hill-climbing without diagnostics."""
    rng = np.random.default_rng(seed)
    records: list[EvalRecord] = []
    cur = DesignPoint(
        topology="shared_bus",
        arbiter="RR",
        bus_width_bits=128,
        bus_freq_mhz=800.0,
        max_burst_beats=8,
        ingress_fifo_depth=4,
        cim_num_macros=4,
        split_rw_channels=True,
    )
    best_tp = -1.0
    for step in range(budget):
        rec = evaluator.evaluate(cur)
        records.append(rec)
        if rec.throughput_gbps > best_tp:
            best_tp = rec.throughput_gbps
            anchor = cur
        else:
            anchor = (
                cur
                if step == 0
                else records[int(np.argmax([r.throughput_gbps for r in records]))].design
            )

        d: dict[str, object] = {
            "topology": anchor.topology,
            "arbiter": anchor.arbiter,
            "bus_width_bits": anchor.bus_width_bits,
            "bus_freq_mhz": anchor.bus_freq_mhz,
            "max_burst_beats": anchor.max_burst_beats,
            "ingress_fifo_depth": anchor.ingress_fifo_depth,
            "cim_num_macros": anchor.cim_num_macros,
            "split_rw_channels": anchor.split_rw_channels,
        }
        field = str(rng.choice(list(d.keys())))
        if field == "topology":
            d["topology"] = str(rng.choice(TOPOLOGIES))
        elif field == "arbiter":
            d["arbiter"] = str(rng.choice(ARBITERS))
        elif field == "bus_width_bits":
            d["bus_width_bits"] = int(rng.choice(BUS_WIDTHS))
        elif field == "bus_freq_mhz":
            d["bus_freq_mhz"] = float(rng.choice(BUS_FREQS))
        elif field == "max_burst_beats":
            d["max_burst_beats"] = int(rng.choice(MAX_BURSTS))
        elif field == "ingress_fifo_depth":
            d["ingress_fifo_depth"] = int(rng.choice(FIFO_DEPTHS))
        elif field == "cim_num_macros":
            d["cim_num_macros"] = int(rng.choice(CIM_MACROS))
        else:
            d["split_rw_channels"] = bool(rng.choice([False, True]))
        cur = DesignPoint(**d)  # type: ignore[arg-type]
    return records


def _random_unseen_point(seen: set[tuple[object, ...]], rng: np.random.Generator) -> DesignPoint:
    for _ in range(64):
        cand = DesignPoint(
            topology=str(rng.choice(TOPOLOGIES)),
            arbiter=str(rng.choice(ARBITERS)),
            bus_width_bits=int(rng.choice(BUS_WIDTHS)),
            bus_freq_mhz=float(rng.choice(BUS_FREQS)),
            max_burst_beats=int(rng.choice(MAX_BURSTS)),
            ingress_fifo_depth=int(rng.choice(FIFO_DEPTHS)),
            cim_num_macros=int(rng.choice(CIM_MACROS)),
            split_rw_channels=bool(rng.choice([False, True])),
        )
        if cand.key() not in seen:
            return cand
    return DesignPoint()


def _stage2_motpe(
    evaluator: DseEvaluator,
    stage1_records: list[EvalRecord],
    budget: int,
    seed: int,
) -> list[EvalRecord]:
    rem_budget = budget - len(stage1_records)
    if rem_budget <= 0:
        return stage1_records[:budget]

    distributions: dict[str, optuna.distributions.BaseDistribution] = {
        "topology": optuna.distributions.CategoricalDistribution(list(TOPOLOGIES)),
        "arbiter": optuna.distributions.CategoricalDistribution(list(ARBITERS)),
        "bus_width_bits": optuna.distributions.CategoricalDistribution(list(BUS_WIDTHS)),
        "bus_freq_mhz": optuna.distributions.CategoricalDistribution(list(BUS_FREQS)),
        "max_burst_beats": optuna.distributions.CategoricalDistribution(list(MAX_BURSTS)),
        "ingress_fifo_depth": optuna.distributions.CategoricalDistribution(list(FIFO_DEPTHS)),
        "cim_num_macros": optuna.distributions.CategoricalDistribution(list(CIM_MACROS)),
        "split_rw_channels": optuna.distributions.CategoricalDistribution([False, True]),
    }

    sampler = optuna.samplers.TPESampler(seed=seed, multivariate=True, n_startup_trials=0)
    study = optuna.create_study(
        directions=["maximize", "minimize", "minimize"],
        sampler=sampler,
    )
    for rec in stage1_records:
        dp = rec.design
        trial = optuna.trial.create_trial(
            params={
                "topology": dp.topology,
                "arbiter": dp.arbiter,
                "bus_width_bits": dp.bus_width_bits,
                "bus_freq_mhz": dp.bus_freq_mhz,
                "max_burst_beats": dp.max_burst_beats,
                "ingress_fifo_depth": dp.ingress_fifo_depth,
                "cim_num_macros": dp.cim_num_macros,
                "split_rw_channels": dp.split_rw_channels,
            },
            distributions=distributions,
            values=[rec.throughput_gbps, rec.normalized_cost, rec.cpu_p99_ns],
        )
        study.add_trial(trial)

    stage2_records: list[EvalRecord] = []

    def _objective(trial: optuna.Trial) -> tuple[float, float, float]:
        dp = DesignPoint(
            topology=str(trial.suggest_categorical("topology", list(TOPOLOGIES))),
            arbiter=str(trial.suggest_categorical("arbiter", list(ARBITERS))),
            bus_width_bits=int(trial.suggest_categorical("bus_width_bits", list(BUS_WIDTHS))),
            bus_freq_mhz=float(trial.suggest_categorical("bus_freq_mhz", list(BUS_FREQS))),
            max_burst_beats=int(trial.suggest_categorical("max_burst_beats", list(MAX_BURSTS))),
            ingress_fifo_depth=int(trial.suggest_categorical("ingress_fifo_depth", list(FIFO_DEPTHS))),
            cim_num_macros=int(trial.suggest_categorical("cim_num_macros", list(CIM_MACROS))),
            split_rw_channels=bool(trial.suggest_categorical("split_rw_channels", [False, True])),
        )
        rec = evaluator.evaluate(dp)
        stage2_records.append(rec)
        return rec.throughput_gbps, rec.normalized_cost, rec.cpu_p99_ns

    study.optimize(_objective, n_trials=rem_budget)
    return stage1_records + stage2_records


def run_blackbox_llm_dse(
    evaluator: DseEvaluator,
    budget: int,
    seed: int = 42,
    warmstart_rounds: int = 12,
    llm_client: LLMClient | None = None,
    workload_label: str = "",
) -> list[EvalRecord]:
    """True BlackBox-LLM DSE: scalar-only live LLM warm-start (no trace diagnostics) + MOTPE."""
    if llm_client is None or not llm_client.can_query:
        raise RuntimeError("BlackBox-LLM requires an active live or verified-replay LLMClient.")

    rng = np.random.default_rng(seed)
    ws_budget = min(warmstart_rounds, budget)
    stage1_records: list[EvalRecord] = []
    seen: set[tuple[object, ...]] = set()

    cur = DesignPoint(
        topology="shared_bus",
        arbiter="RR",
        bus_width_bits=128,
        bus_freq_mhz=1000.0,
        max_burst_beats=16,
        ingress_fifo_depth=8,
        cim_num_macros=4,
        split_rw_channels=True,
    )
    for step in range(ws_budget):
        rec = evaluator.evaluate(cur)
        stage1_records.append(rec)
        seen.add(cur.key())
        if step + 1 >= ws_budget:
            break

        user_prompt = build_blackbox_prompt(
            stage1_records, step=step, seed=seed, workload_label=workload_label
        )
        raw_prop = llm_client.chat_json(BLACKBOX_LLM_SYSTEM_PROMPT, user_prompt)
        parsed = _parse_llm_design_point(raw_prop)
        if parsed is None or parsed.key() in seen:
            # One explicit repair/dedup attempt if invalid or duplicate
            retry_prompt = (
                user_prompt
                + f"\nPrevious proposal was invalid or already evaluated ({raw_prop}). "
                "Pick a strictly legal, unseen DesignPoint from the discrete space."
            )
            raw_retry = llm_client.chat_json(BLACKBOX_LLM_SYSTEM_PROMPT, retry_prompt)
            parsed = _parse_llm_design_point(raw_retry)
        if parsed is not None and parsed.key() not in seen:
            cur = parsed
        else:
            cur = _random_unseen_point(seen, rng)

    return _stage2_motpe(evaluator, stage1_records, budget=budget, seed=seed)


def _propose_trace_rule_candidate(
    rec: EvalRecord,
    diag: BottleneckDiagnosis | None,
    seen: set[tuple[object, ...]],
    rng: np.random.Generator,
    step: int,
) -> DesignPoint:
    """Deterministic physical-rule Proposer translating 6-state trace diagnosis into Pareto moves."""
    cur = rec.design
    topo = cur.topology
    arb = cur.arbiter
    width = cur.bus_width_bits
    freq = cur.bus_freq_mhz
    burst = cur.max_burst_beats
    fifo = cur.ingress_fifo_depth
    cim = cur.cim_num_macros
    split_rw = cur.split_rw_channels

    if diag is not None:
        mode = step % 4
        if mode == 0:
            if diag.quadrants["rho_contention"] >= 0.05 or topo == "shared_bus":
                topo = "crossbar"
            if diag.cim_weight_reload_ratio >= 0.25:
                cim = 16 if step >= 4 else 8
            width = 512 if step >= 4 else 256
            freq = 1500.0 if step >= 4 else 1200.0
            burst = 32
            fifo = 16
            arb = "DRR" if step % 8 == 0 else "AXI4_QOS"
            split_rw = True
        elif mode == 1:
            topo = "crossbar" if step % 8 < 4 else "hierarchical_bus"
            arb = "FP" if diag.cpu_p99_latency_ns > 80.0 else "AXI4_QOS"
            width = 256 if step % 8 < 4 else 512
            freq = 1500.0 if step % 8 < 4 else 1200.0
            burst = 16
            fifo = 8
            cim = 8
            split_rw = True
        elif mode == 2:
            topo = "shared_bus"
            arb = "FP" if step % 8 < 4 else "AXI4_QOS"
            width = 64 if step % 8 < 4 else 128
            freq = 400.0 if step % 8 < 4 else 600.0
            burst = 16
            fifo = 4
            cim = 2 if step % 8 < 4 else 4
            split_rw = False if step % 8 < 4 else True
        else:
            topo = "hierarchical_bus" if step % 8 < 4 else "shared_bus"
            arb = "AXI4_QOS" if step % 8 < 4 else "DRR"
            width = 256 if step % 8 < 4 else 512
            freq = 800.0 if step % 8 < 4 else 1000.0
            burst = 32
            fifo = 8
            cim = 8 if step % 8 < 4 else 16
            split_rw = True

    cand = DesignPoint(
        topology=topo,
        arbiter=arb,
        bus_width_bits=width,
        bus_freq_mhz=freq,
        max_burst_beats=burst,
        ingress_fifo_depth=fifo,
        cim_num_macros=cim,
        split_rw_channels=split_rw,
    )
    if cand.key() not in seen:
        return cand
    return _random_unseen_point(seen, rng)


def run_trace_guided_hybrid_dse(
    evaluator: DseEvaluator,
    budget: int,
    seed: int = 42,
    warmstart_rounds: int = 12,
    llm_client: LLMClient | None = None,
    workload_label: str = "",
) -> list[EvalRecord]:
    """Stage 1: Trace-Guided Warm-Start (live LLM Proposer-Critic if llm_client given, else deterministic rules)
    -> Stage 2: MOTPE seeded with Stage-1 FrozenTrials.
    """
    rng = np.random.default_rng(seed)
    ws_budget = min(warmstart_rounds, budget)

    stage1_records: list[EvalRecord] = []
    seen: set[tuple[object, ...]] = set()

    cur = DesignPoint(
        topology="shared_bus",
        arbiter="RR",
        bus_width_bits=128,
        bus_freq_mhz=1000.0,
        max_burst_beats=16,
        ingress_fifo_depth=8,
        cim_num_macros=4,
        split_rw_channels=True,
    )
    for step in range(ws_budget):
        rec = evaluator.evaluate(cur)
        stage1_records.append(rec)
        seen.add(cur.key())
        if step + 1 >= ws_budget:
            break

        diag: BottleneckDiagnosis | None = None
        if rec.result is not None:
            arch = apply_design_point(evaluator.base_arch, cur)
            diag = diagnose_bottlenecks(arch, rec.result)

        if llm_client is not None:
            if not llm_client.can_query:
                raise RuntimeError("LLM-Trace-Hybrid requires live or verified-replay LLMClient.")
            assert diag is not None
            user_prompt = build_proposer_critic_prompt(
                diag, stage1_records, step=step, seed=seed, workload_label=workload_label
            )
            raw_prop = llm_client.chat_json(PROPOSER_CRITIC_SYSTEM_PROMPT, user_prompt)
            parsed = _parse_llm_design_point(raw_prop)
            if parsed is None or parsed.key() in seen:
                retry_prompt = (
                    user_prompt
                    + f"\nPrevious proposal was invalid or already evaluated ({raw_prop}). "
                    "Pick a strictly legal, unseen DesignPoint from the discrete space."
                )
                raw_retry = llm_client.chat_json(PROPOSER_CRITIC_SYSTEM_PROMPT, retry_prompt)
                parsed = _parse_llm_design_point(raw_retry)
            cur = parsed if (parsed is not None and parsed.key() not in seen) else _random_unseen_point(seen, rng)
        else:
            cur = _propose_trace_rule_candidate(rec, diag, seen, rng, step)

    return _stage2_motpe(evaluator, stage1_records, budget=budget, seed=seed)
