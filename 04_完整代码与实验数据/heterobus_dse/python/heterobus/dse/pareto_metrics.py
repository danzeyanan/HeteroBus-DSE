"""Pareto dominance, 3D Hypervolume (pymoo HV), TOPSIS Knee-Point, and Wilcoxon rank-sum test."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from pymoo.indicators.hv import HV
from scipy.stats import mannwhitneyu

from .space import EvalRecord

# Fixed reference bounds for consistent 3D Hypervolume across algorithms:
# Objective minimization vector: [-throughput_gbps, normalized_cost, cpu_p99_ns]
# Normalized to [0, 1]^3 with reference point [1.1, 1.1, 1.1]
TP_REF_MAX = 40.0
COST_REF_MAX = 30.0
LAT_REF_MAX = 500.0


def _norm_obj(rec: EvalRecord) -> NDArray[np.float64]:
    f_tp = max(0.0, min(1.0, 1.0 - rec.throughput_gbps / TP_REF_MAX))
    f_cost = max(0.0, min(1.0, rec.normalized_cost / COST_REF_MAX))
    f_lat = max(0.0, min(1.0, rec.cpu_p99_ns / LAT_REF_MAX))
    return np.array([f_tp, f_cost, f_lat], dtype=np.float64)


def pareto_front(records: list[EvalRecord]) -> list[EvalRecord]:
    """Extract non-dominated feasible records (max throughput, min cost, min cpu_p99)."""
    feasible = [r for r in records if r.feasible and not r.pruned_by_f0]
    if not feasible:
        return []
    # Deduplicate by design key
    uniq_map = {r.design.key(): r for r in feasible}
    uniq = list(uniq_map.values())
    objs = np.array([_norm_obj(r) for r in uniq])
    n = len(uniq)
    is_dom = np.zeros(n, dtype=bool)
    for i in range(n):
        if is_dom[i]:
            continue
        for j in range(n):
            if i == j:
                continue
            if np.all(objs[j] <= objs[i]) and np.any(objs[j] < objs[i]):
                is_dom[i] = True
                break
    return [uniq[i] for i in range(n) if not is_dom[i]]


def compute_hypervolume(records: list[EvalRecord]) -> float:
    """Compute 3D Hypervolume indicator over normalized [0,1]^3 minimization space."""
    pf = pareto_front(records)
    if not pf:
        return 0.0
    pts = np.array([_norm_obj(r) for r in pf], dtype=np.float64)
    hv = HV(ref_point=np.array([1.1, 1.1, 1.1], dtype=np.float64))
    val = hv(pts)
    return float(val) if val is not None else 0.0


def hypervolume_convergence_curve(records: list[EvalRecord]) -> list[float]:
    """Compute cumulative Hypervolume after each evaluation step."""
    curve: list[float] = []
    seen: list[EvalRecord] = []
    for r in records:
        seen.append(r)
        curve.append(compute_hypervolume(seen))
    return curve


def select_knee_point_topsis(
    front: list[EvalRecord],
    weights: tuple[float, float, float] = (0.45, 0.30, 0.25),
) -> EvalRecord | None:
    """Select recommended architecture knee-point on Pareto front via TOPSIS."""
    if not front:
        return None
    if len(front) == 1:
        return front[0]
    mat = np.array([_norm_obj(r) for r in front], dtype=np.float64)
    denom = np.linalg.norm(mat, axis=0)
    denom = np.where(denom < 1e-12, 1.0, denom)
    w = np.array(weights, dtype=np.float64)
    weighted = (mat / denom) * w
    ideal_best = weighted.min(axis=0)
    ideal_worst = weighted.max(axis=0)
    d_best = np.linalg.norm(weighted - ideal_best, axis=1)
    d_worst = np.linalg.norm(weighted - ideal_worst, axis=1)
    closeness = d_worst / np.maximum(d_best + d_worst, 1e-12)
    best_idx = int(np.argmax(closeness))
    return front[best_idx]


def wilcoxon_ranksum_test(
    samples_a: list[float],
    samples_b: list[float],
) -> tuple[float, float]:
    """One-sided Mann-Whitney U / Wilcoxon rank-sum test (H1: A > B)."""
    res = mannwhitneyu(samples_a, samples_b, alternative="greater")
    return float(res.statistic), float(res.pvalue)
