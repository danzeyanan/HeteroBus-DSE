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
    "Given compact 6-state orthogonal wall-clock bottleneck attribution (c=compute, aw=arb_wait, bx=bus_xfer, "
    "mem=memory, rw=resp_wait, os=outstanding_stall) and observed evaluations, propose K distinct, novel, "
    "complementary DesignPoint objects not already evaluated from:\n"
    + _DESIGN_SPACE_SPEC
    + 'Return JSON strictly matching {"candidates":[{"topology":...,"arbiter":...,"bus_width_bits":...,'
    '"bus_freq_mhz":...,"max_burst_beats":...,"ingress_fifo_depth":...,"cim_num_macros":...,'
    '"split_rw_channels":...}]}. Keep thinking brief and output compact JSON only without extra keys or prose.'
)

BLACKBOX_LLM_SYSTEM_PROMPT = (
    "You are an optimizer performing black-box multi-objective Design Space Exploration "
    "(maximize throughput_gbps, minimize normalized_cost, minimize cpu_p99_ns). "
    "Given ONLY previous design points and their scalar objective values (no internal trace diagnostics), "
    "propose K distinct, novel, complementary DesignPoint objects not already evaluated from:\n"
    + _DESIGN_SPACE_SPEC
    + 'Return JSON strictly matching {"candidates":[{"topology":...,"arbiter":...,"bus_width_bits":...,'
    '"bus_freq_mhz":...,"max_burst_beats":...,"ingress_fifo_depth":...,"cim_num_macros":...,'
    '"split_rw_channels":...}]}. Keep thinking brief and output compact JSON only without extra keys or prose.'
)

_CSV_HEADER = "topo,arb,w,f,burst,fifo,cim,split|tp,cost,p99"


def _format_eval_csv_row(rec: EvalRecord) -> str:
    d = rec.design
    return (
        f"{d.topology},{d.arbiter},{d.bus_width_bits},{d.bus_freq_mhz:g},"
        f"{d.max_burst_beats},{d.ingress_fifo_depth},{d.cim_num_macros},{int(d.split_rw_channels)}|"
        f"{rec.throughput_gbps:.2f},{rec.normalized_cost:.3f},{rec.cpu_p99_ns:.1f}"
    )


def _format_diag_compact(diag: BottleneckDiagnosis) -> str:
    q = diag.quadrants
    acts = ";".join(diag.recommended_actions[:2])
    return (
        f"reg={diag.dominant_regime},"
        f"c={q.get('rho_compute', 0.0):.3f},"
        f"aw={q.get('rho_arb_wait', 0.0):.3f},"
        f"bx={q.get('rho_bus_xfer', 0.0):.3f},"
        f"mem={q.get('rho_memory', 0.0):.3f},"
        f"rw={q.get('rho_resp_wait', 0.0):.3f},"
        f"os={q.get('rho_outstanding_stall', 0.0):.3f},"
        f"util={diag.bus_utilization:.3f},"
        f"cim_rl={diag.cim_weight_reload_ratio:.3f},"
        f"row_conf={diag.dram_row_conflict_rate:.3f},"
        f"act={acts}"
    )


def build_proposer_critic_prompt(
    diag: BottleneckDiagnosis,
    history: list[EvalRecord],
    step: int,
    seed: int = 0,
    workload_label: str = "",
) -> str:
    """Build compact cache-friendly prompt summarizing 6-state trace attribution & history."""
    rows = "\n".join(_format_eval_csv_row(r) for r in history[-8:])
    return (
        f"Workload:{workload_label}\n"
        f"Cols:{_CSV_HEADER}\n"
        f"History:\n{rows}\n"
        f"Diag:{_format_diag_compact(diag)}\n"
        f"Count:{len(history)},Step:{step},Seed:{seed}"
    )


def build_blackbox_prompt(
    history: list[EvalRecord],
    step: int,
    seed: int = 0,
    workload_label: str = "",
) -> str:
    """Build compact scalar-only prompt without internal SystemC trace attribution."""
    rows = "\n".join(_format_eval_csv_row(r) for r in history[-8:])
    return (
        f"Workload:{workload_label}\n"
        f"Cols:{_CSV_HEADER}\n"
        f"History:\n{rows}\n"
        f"Count:{len(history)},Step:{step},Seed:{seed}"
    )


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
        raw_split = raw["split_rw_channels"]
        if isinstance(raw_split, bool):
            split_rw = raw_split
        elif isinstance(raw_split, int):
            split_rw = bool(raw_split)
        elif isinstance(raw_split, str):
            split_rw = raw_split.strip().lower() in ("true", "1", "yes")
        else:
            split_rw = bool(raw_split)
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


def _parse_llm_design_batch(
    raw: dict[str, Any],
    seen: set[tuple[object, ...]],
    limit: int,
) -> list[DesignPoint]:
    """Extract up to `limit` unique unseen legal DesignPoints from batch or single-point JSON."""
    raw_items: list[Any]
    cands = raw.get("candidates")
    if isinstance(cands, list):
        raw_items = cands
    elif "topology" in raw:
        raw_items = [raw]
    else:
        return []

    out: list[DesignPoint] = []
    batch_seen = set(seen)
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        dp = _parse_llm_design_point(item)
        if dp is None or dp.key() in batch_seen:
            continue
        batch_seen.add(dp.key())
        out.append(dp)
        if len(out) >= limit:
            break
    return out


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
    batch_size: int = 4,
) -> list[EvalRecord]:
    """True BlackBox-LLM DSE: scalar-only multi-turn batch LLM warm-start + MOTPE."""
    if llm_client is None or not llm_client.can_query:
        raise RuntimeError("BlackBox-LLM requires an active live or verified-replay LLMClient.")

    rng = np.random.default_rng(seed)
    ws_budget = min(warmstart_rounds, budget)
    eff_batch = max(1, batch_size)
    stage1_records: list[EvalRecord] = []
    seen: set[tuple[object, ...]] = set()

    anchor = DesignPoint(
        topology="shared_bus",
        arbiter="RR",
        bus_width_bits=128,
        bus_freq_mhz=1000.0,
        max_burst_beats=16,
        ingress_fifo_depth=8,
        cim_num_macros=4,
        split_rw_channels=True,
    )
    if ws_budget > 0:
        anchor_rec = evaluator.evaluate(anchor)
        stage1_records.append(anchor_rec)
        seen.add(anchor.key())

    messages: list[dict[str, str]] = [{"role": "system", "content": BLACKBOX_LLM_SYSTEM_PROMPT}]
    last_batch_recs: list[EvalRecord] = stage1_records[:]
    turn_idx = 0

    while len(stage1_records) < ws_budget:
        cur_k = min(eff_batch, ws_budget - len(stage1_records))
        rows = "\n".join(_format_eval_csv_row(r) for r in last_batch_recs)
        if turn_idx == 0:
            user_msg = (
                f"Workload:{workload_label}\n"
                f"Cols:{_CSV_HEADER}\n"
                f"Anchor:\n{rows}\n"
                f"Seed:{seed}. Propose {cur_k} distinct novel candidates."
            )
        else:
            user_msg = f"Observed:\n{rows}\nPropose {cur_k} distinct novel candidates."

        messages.append({"role": "user", "content": user_msg})
        raw_prop = llm_client.chat_messages_json(messages)
        messages.append(
            {
                "role": "assistant",
                "content": json.dumps(raw_prop, separators=(",", ":"), ensure_ascii=False),
            }
        )
        batch_dps = _parse_llm_design_batch(raw_prop, seen, cur_k)

        if len(batch_dps) < cur_k:
            need = cur_k - len(batch_dps)
            temp_seen = seen | {dp.key() for dp in batch_dps}
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"Need {need} more legal unseen candidates "
                        'as JSON {"candidates":[...]}.'
                    ),
                }
            )
            raw_retry = llm_client.chat_messages_json(messages)
            messages.append(
                {
                    "role": "assistant",
                    "content": json.dumps(raw_retry, separators=(",", ":"), ensure_ascii=False),
                }
            )
            batch_dps.extend(_parse_llm_design_batch(raw_retry, temp_seen, need))

        temp_seen = seen | {dp.key() for dp in batch_dps}
        while len(batch_dps) < cur_k:
            fallback_dp = _random_unseen_point(temp_seen, rng)
            temp_seen.add(fallback_dp.key())
            batch_dps.append(fallback_dp)

        new_recs = evaluator.evaluate_batch(batch_dps)
        stage1_records.extend(new_recs)
        seen.update(r.design.key() for r in new_recs)
        last_batch_recs = new_recs
        turn_idx += 1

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
    batch_size: int = 4,
) -> list[EvalRecord]:
    """Stage 1: Trace-Guided Warm-Start (batched multi-turn LLM if llm_client given, else deterministic rules)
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

    if llm_client is not None:
        if not llm_client.can_query:
            raise RuntimeError("LLM-Trace-Hybrid requires live or verified-replay LLMClient.")

        eff_batch = max(1, batch_size)
        if ws_budget > 0:
            anchor_rec = evaluator.evaluate(cur)
            stage1_records.append(anchor_rec)
            seen.add(cur.key())

        messages: list[dict[str, str]] = [{"role": "system", "content": PROPOSER_CRITIC_SYSTEM_PROMPT}]
        last_batch_recs: list[EvalRecord] = stage1_records[:]
        turn_idx = 0

        while len(stage1_records) < ws_budget:
            cur_k = min(eff_batch, ws_budget - len(stage1_records))
            rows = "\n".join(_format_eval_csv_row(r) for r in last_batch_recs)
            diag_lines: list[str] = []
            for r in last_batch_recs:
                if r.result is not None:
                    arch = apply_design_point(evaluator.base_arch, r.design)
                    d_obj = diagnose_bottlenecks(arch, r.result)
                    diag_lines.append(_format_diag_compact(d_obj))
            diag_block = "\n".join(diag_lines) if diag_lines else "pruned_by_f0"

            if turn_idx == 0:
                user_msg = (
                    f"Workload:{workload_label}\n"
                    f"Cols:{_CSV_HEADER}\n"
                    f"Anchor:\n{rows}\n"
                    f"Diag:\n{diag_block}\n"
                    f"Seed:{seed}. Propose {cur_k} distinct novel candidates."
                )
            else:
                user_msg = (
                    f"Observed:\n{rows}\n"
                    f"Diag:\n{diag_block}\n"
                    f"Propose {cur_k} distinct novel candidates."
                )

            messages.append({"role": "user", "content": user_msg})
            raw_prop = llm_client.chat_messages_json(messages)
            messages.append(
                {
                    "role": "assistant",
                    "content": json.dumps(raw_prop, separators=(",", ":"), ensure_ascii=False),
                }
            )
            batch_dps = _parse_llm_design_batch(raw_prop, seen, cur_k)

            if len(batch_dps) < cur_k:
                need = cur_k - len(batch_dps)
                temp_seen = seen | {dp.key() for dp in batch_dps}
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"Need {need} more legal unseen candidates "
                            'as JSON {"candidates":[...]}.'
                        ),
                    }
                )
                raw_retry = llm_client.chat_messages_json(messages)
                messages.append(
                    {
                        "role": "assistant",
                        "content": json.dumps(raw_retry, separators=(",", ":"), ensure_ascii=False),
                    }
                )
                batch_dps.extend(_parse_llm_design_batch(raw_retry, temp_seen, need))

            temp_seen = seen | {dp.key() for dp in batch_dps}
            while len(batch_dps) < cur_k:
                fallback_dp = _random_unseen_point(temp_seen, rng)
                temp_seen.add(fallback_dp.key())
                batch_dps.append(fallback_dp)

            new_recs = evaluator.evaluate_batch(batch_dps)
            stage1_records.extend(new_recs)
            seen.update(r.design.key() for r in new_recs)
            last_batch_recs = new_recs
            turn_idx += 1
    else:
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

            cur = _propose_trace_rule_candidate(rec, diag, seen, rng, step)

    return _stage2_motpe(evaluator, stage1_records, budget=budget, seed=seed)
