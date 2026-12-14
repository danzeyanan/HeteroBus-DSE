"""Multi-Objective DSE Explorers: Sobol/Grid, NSGA-II (pymoo), MOTPE (Optuna), BoTorch qNEHVI."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import optuna
import torch
from botorch.acquisition.multi_objective.monte_carlo import qNoisyExpectedHypervolumeImprovement
from botorch.fit import fit_gpytorch_mll
from botorch.models import SingleTaskGP
from botorch.optim.optimize import optimize_acqf
from botorch.sampling.normal import SobolQMCNormalSampler
from gpytorch.mlls import ExactMarginalLogLikelihood
from numpy.typing import NDArray
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.problem import ElementwiseProblem
from pymoo.optimize import minimize
from scipy.stats import qmc

from .pareto_metrics import COST_REF_MAX, LAT_REF_MAX, TP_REF_MAX
from .space import (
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
)

optuna.logging.set_verbosity(optuna.logging.WARNING)


def run_sobol_explorer(
    evaluator: DseEvaluator,
    budget: int,
    seed: int = 42,
) -> list[EvalRecord]:
    """Quasi-Monte Carlo Sobol baseline explorer."""
    sampler = qmc.Sobol(d=8, scramble=True, seed=seed)
    n_pow2 = 1
    while n_pow2 < budget:
        n_pow2 *= 2
    samples = sampler.random(n_pow2)[:budget]
    records: list[EvalRecord] = []
    for row in samples:
        dp = DesignPoint.from_unit_vector([float(x) for x in row])
        records.append(evaluator.evaluate(dp))
    return records


def run_nsga2_explorer(
    evaluator: DseEvaluator,
    budget: int,
    seed: int = 42,
    initial_seeds: list[DesignPoint] | None = None,
) -> list[EvalRecord]:
    """Real pymoo NSGA-II multi-objective genetic explorer."""
    records: list[EvalRecord] = []

    class _BusProblem(ElementwiseProblem):  # type: ignore[misc]
        def __init__(self) -> None:
            super().__init__(n_var=8, n_obj=3, xl=0.0, xu=1.0)

        def _evaluate(self, x: NDArray[np.float64], out: dict[str, Any], *args: Any, **kwargs: Any) -> None:
            dp = DesignPoint.from_unit_vector([float(v) for v in x])
            rec = evaluator.evaluate(dp)
            records.append(rec)
            out["F"] = [
                -rec.throughput_gbps,
                rec.normalized_cost,
                rec.cpu_p99_ns,
            ]

    pop_size = 10 if budget >= 20 else max(4, budget // 2)
    n_gen = max(2, (budget + pop_size - 1) // pop_size)

    if initial_seeds:
        rng = np.random.default_rng(seed)
        init_pop = np.array([dp.to_unit_vector() for dp in initial_seeds[:pop_size]], dtype=np.float64)
        if len(init_pop) < pop_size:
            extra = rng.uniform(0.0, 1.0, size=(pop_size - len(init_pop), 8))
            init_pop = np.vstack([init_pop, extra])
        algo = NSGA2(pop_size=pop_size, sampling=init_pop)
    else:
        algo = NSGA2(pop_size=pop_size)

    minimize(_BusProblem(), algo, ("n_gen", n_gen), seed=seed, verbose=False)
    return records[:budget]


def run_motpe_explorer(
    evaluator: DseEvaluator,
    budget: int,
    seed: int = 42,
    initial_seeds: list[DesignPoint] | None = None,
) -> list[EvalRecord]:
    """Real Optuna Multi-Objective TPE (MOTPE) explorer with optional warm-start seeds."""
    records: list[EvalRecord] = []
    sampler = optuna.samplers.TPESampler(seed=seed, multivariate=True)
    study = optuna.create_study(
        directions=["maximize", "minimize", "minimize"],
        sampler=sampler,
    )

    if initial_seeds:
        for dp in initial_seeds:
            study.enqueue_trial(
                {
                    "topology": dp.topology,
                    "arbiter": dp.arbiter,
                    "bus_width_bits": dp.bus_width_bits,
                    "bus_freq_mhz": dp.bus_freq_mhz,
                    "max_burst_beats": dp.max_burst_beats,
                    "ingress_fifo_depth": dp.ingress_fifo_depth,
                    "cim_num_macros": dp.cim_num_macros,
                    "split_rw_channels": dp.split_rw_channels,
                }
            )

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
        records.append(rec)
        return rec.throughput_gbps, rec.normalized_cost, rec.cpu_p99_ns

    study.optimize(_objective, n_trials=budget)
    return records


def run_botorch_qnehvi_explorer(
    evaluator: DseEvaluator,
    budget: int,
    seed: int = 42,
    n_init: int = 8,
) -> list[EvalRecord]:
    """Real BoTorch SingleTaskGP + qNEHVI multi-objective Bayesian optimization (CPU torch)."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    records: list[EvalRecord] = []
    n_init_eff = min(n_init, budget)
    sampler = qmc.Sobol(d=8, scramble=True, seed=seed)
    n_pow2 = 1
    while n_pow2 < n_init_eff:
        n_pow2 *= 2
    init_x = sampler.random(n_pow2)[:n_init_eff]

    train_x_list: list[list[float]] = []
    train_y_list: list[list[float]] = []

    def _to_max_y(rec: EvalRecord) -> list[float]:
        # BoTorch maximizes all objectives in [0, 1]
        y_tp = max(0.0, min(1.0, rec.throughput_gbps / TP_REF_MAX))
        y_cost = max(0.0, min(1.0, 1.0 - rec.normalized_cost / COST_REF_MAX))
        y_lat = max(0.0, min(1.0, 1.0 - rec.cpu_p99_ns / LAT_REF_MAX))
        return [y_tp, y_cost, y_lat]

    for row in init_x:
        vec = [float(v) for v in row]
        dp = DesignPoint.from_unit_vector(vec)
        rec = evaluator.evaluate(dp)
        records.append(rec)
        train_x_list.append(vec)
        train_y_list.append(_to_max_y(rec))

    bounds = torch.stack([torch.zeros(8, dtype=torch.double), torch.ones(8, dtype=torch.double)])
    ref_point = torch.tensor([-0.1, -0.1, -0.1], dtype=torch.double)

    batch_q = 4
    while len(records) < budget:
        cur_q = min(batch_q, budget - len(records))
        train_x = torch.tensor(train_x_list, dtype=torch.double)
        train_y = torch.tensor(train_y_list, dtype=torch.double)
        next_vecs: list[list[float]] = []
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = SingleTaskGP(train_x, train_y)
                mll = ExactMarginalLogLikelihood(model.likelihood, model)
                fit_gpytorch_mll(mll)
                mc_sampler = SobolQMCNormalSampler(sample_shape=torch.Size([16]))
                acq = qNoisyExpectedHypervolumeImprovement(
                    model=model,
                    ref_point=ref_point,
                    X_baseline=train_x,
                    prune_baseline=True,
                    sampler=mc_sampler,
                )
                cand, _ = optimize_acqf(
                    acq_function=acq,
                    bounds=bounds,
                    q=cur_q,
                    num_restarts=2,
                    raw_samples=16,
                    options={"maxiter": 40},
                )
                for row_t in cand.detach().cpu().numpy():
                    next_vecs.append([float(v) for v in row_t])
        except Exception:
            for _ in range(cur_q):
                next_vecs.append([float(v) for v in np.random.uniform(0.0, 1.0, size=8)])

        for next_vec in next_vecs:
            dp = DesignPoint.from_unit_vector(next_vec)
            rec = evaluator.evaluate(dp)
            records.append(rec)
            train_x_list.append(next_vec)
            train_y_list.append(_to_max_y(rec))

    return records
