"""Pareto dominance, frozen-union 3D Hypervolume (pymoo HV), TOPSIS, Holm-Bonferroni & Vargha-Delaney A12."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from pymoo.indicators.hv import HV
from scipy.stats import mannwhitneyu

from .space import EvalRecord

# Legacy fallback defaults when computing single-run HV without a campaign union
TP_REF_MAX = 40.0
COST_REF_MAX = 30.0
LAT_REF_MAX = 500.0


@dataclass(frozen=True)
class FrozenObjectiveBounds:
    tp_min: float
    tp_max: float
    cost_min: float
    cost_max: float
    lat_min: float
    lat_max: float

    def to_dict(self) -> dict[str, float]:
        return {
            "tp_min": round(self.tp_min, 6),
            "tp_max": round(self.tp_max, 6),
            "cost_min": round(self.cost_min, 6),
            "cost_max": round(self.cost_max, 6),
            "lat_min": round(self.lat_min, 6),
            "lat_max": round(self.lat_max, 6),
        }


def compute_frozen_bounds(records: list[EvalRecord]) -> FrozenObjectiveBounds:
    """Derive non-truncating objective normalization bounds from the union of feasible records."""
    feasible = [r for r in records if r.feasible and not r.pruned_by_f0]
    if not feasible:
        return FrozenObjectiveBounds(0.0, TP_REF_MAX, 0.0, COST_REF_MAX, 0.0, LAT_REF_MAX)
    tps = [r.throughput_gbps for r in feasible]
    costs = [r.normalized_cost for r in feasible]
    lats = [r.cpu_p99_ns for r in feasible]
    tp_min = min(0.0, min(tps))
    tp_max = max(max(tps) * 1.05, tp_min + 1e-6)
    cost_min = min(0.0, min(costs))
    cost_max = max(max(costs) * 1.05, cost_min + 1e-6)
    lat_min = min(0.0, min(lats))
    lat_max = max(max(lats) * 1.05, lat_min + 1e-6)
    return FrozenObjectiveBounds(
        tp_min=tp_min,
        tp_max=tp_max,
        cost_min=cost_min,
        cost_max=cost_max,
        lat_min=lat_min,
        lat_max=lat_max,
    )


def _norm_obj(rec: EvalRecord, bounds: FrozenObjectiveBounds | None = None) -> NDArray[np.float64]:
    if bounds is None:
        f_tp = max(0.0, min(1.0, 1.0 - rec.throughput_gbps / TP_REF_MAX))
        f_cost = max(0.0, min(1.0, rec.normalized_cost / COST_REF_MAX))
        f_lat = max(0.0, min(1.0, rec.cpu_p99_ns / LAT_REF_MAX))
        return np.array([f_tp, f_cost, f_lat], dtype=np.float64)

    f_tp = (bounds.tp_max - rec.throughput_gbps) / max(bounds.tp_max - bounds.tp_min, 1e-9)
    f_cost = (rec.normalized_cost - bounds.cost_min) / max(bounds.cost_max - bounds.cost_min, 1e-9)
    f_lat = (rec.cpu_p99_ns - bounds.lat_min) / max(bounds.lat_max - bounds.lat_min, 1e-9)
    return np.array([f_tp, f_cost, f_lat], dtype=np.float64)


def pareto_front(
    records: list[EvalRecord],
    bounds: FrozenObjectiveBounds | None = None,
) -> list[EvalRecord]:
    """Extract non-dominated feasible records (max throughput, min cost, min cpu_p99)."""
    feasible = [r for r in records if r.feasible and not r.pruned_by_f0]
    if not feasible:
        return []
    uniq_map = {r.design.key(): r for r in feasible}
    uniq = list(uniq_map.values())
    objs = np.array(
        [[-r.throughput_gbps, r.normalized_cost, r.cpu_p99_ns] for r in uniq],
        dtype=np.float64,
    )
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


def compute_hypervolume(
    records: list[EvalRecord],
    bounds: FrozenObjectiveBounds | None = None,
) -> float:
    """Compute 3D Hypervolume indicator over normalized minimization space."""
    pf = pareto_front(records, bounds=bounds)
    if not pf:
        return 0.0
    pts = np.array([_norm_obj(r, bounds=bounds) for r in pf], dtype=np.float64)
    hv = HV(ref_point=np.array([1.1, 1.1, 1.1], dtype=np.float64))
    val = hv(pts)
    return float(val) if val is not None else 0.0


def hypervolume_convergence_curve(
    records: list[EvalRecord],
    bounds: FrozenObjectiveBounds | None = None,
) -> list[float]:
    """Compute cumulative Hypervolume after each evaluation step."""
    curve: list[float] = []
    seen: list[EvalRecord] = []
    for r in records:
        seen.append(r)
        curve.append(compute_hypervolume(seen, bounds=bounds))
    return curve


def select_knee_point_topsis(
    front: list[EvalRecord],
    weights: tuple[float, float, float] = (0.45, 0.30, 0.25),
    bounds: FrozenObjectiveBounds | None = None,
) -> EvalRecord | None:
    """Select recommended architecture knee-point on Pareto front via TOPSIS."""
    if not front:
        return None
    if len(front) == 1:
        return front[0]
    eff_bounds = bounds or compute_frozen_bounds(front)
    mat = np.array([_norm_obj(r, bounds=eff_bounds) for r in front], dtype=np.float64)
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
    if not samples_a or not samples_b:
        return float("nan"), 1.0
    res = mannwhitneyu(samples_a, samples_b, alternative="greater")
    return float(res.statistic), float(res.pvalue)


def vargha_delaney_a12(samples_a: list[float], samples_b: list[float]) -> float:
    """Stochastic superiority effect size A12 = P(A > B) + 0.5 * P(A == B)."""
    if not samples_a or not samples_b:
        return 0.5
    wins = 0.0
    for a in samples_a:
        for b in samples_b:
            if a > b:
                wins += 1.0
            elif a == b:
                wins += 0.5
    return wins / float(len(samples_a) * len(samples_b))


def holm_bonferroni_adjust(p_values: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni step-down adjusted p-values across multiple comparisons.

    Preserves NaN entries instead of clamping them to 0.0.
    """
    if not p_values:
        return {}
    adjusted: dict[str, float] = {}
    finite_items: list[tuple[str, float]] = []
    for name, p in p_values.items():
        if math.isnan(p):
            adjusted[name] = float("nan")
        else:
            finite_items.append((name, min(1.0, max(0.0, float(p)))))
    ordered = sorted(finite_items, key=lambda kv: kv[1])
    m = len(ordered)
    prev = 0.0
    for rank, (name, p) in enumerate(ordered):
        cand = min(1.0, max(prev, p * float(m - rank)))
        adjusted[name] = cand
        prev = cand
    return adjusted
