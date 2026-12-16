"""Multi-Objective DSE Explorers: Sobol, discrete NSGA-II (pymoo), MOTPE (Optuna), mixed-encoded BoTorch qNEHVI."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import optuna
import torch
from botorch.acquisition.multi_objective.logei import qLogNoisyExpectedHypervolumeImprovement
from botorch.fit import fit_gpytorch_mll
from botorch.models import SingleTaskGP
from botorch.sampling.normal import SobolQMCNormalSampler
from gpytorch.mlls import ExactMarginalLogLikelihood
from numpy.typing import NDArray
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.problem import ElementwiseProblem
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.operators.repair.rounding import RoundingRepair
from pymoo.operators.sampling.rnd import IntegerRandomSampling
from pymoo.optimize import minimize
from scipy.stats import qmc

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
    dps = [DesignPoint.from_unit_vector([float(x) for x in row]) for row in samples]
    return evaluator.evaluate_batch(dps)


def run_nsga2_explorer(
    evaluator: DseEvaluator,
    budget: int,
    seed: int = 42,
    initial_seeds: list[DesignPoint] | None = None,
) -> list[EvalRecord]:
    """Real pymoo NSGA-II multi-objective explorer with discrete integer encoding & RoundingRepair."""
    records: list[EvalRecord] = []
    xu = np.array(
        [
            len(TOPOLOGIES) - 1,
            len(ARBITERS) - 1,
            len(BUS_WIDTHS) - 1,
            len(BUS_FREQS) - 1,
            len(MAX_BURSTS) - 1,
            len(FIFO_DEPTHS) - 1,
            len(CIM_MACROS) - 1,
            1,
        ],
        dtype=np.int64,
    )

    def _from_int_vec(x: NDArray[Any]) -> DesignPoint:
        idx = [max(0, min(int(xu[k]), int(round(float(x[k]))))) for k in range(8)]
        return DesignPoint(
            topology=TOPOLOGIES[idx[0]],
            arbiter=ARBITERS[idx[1]],
            bus_width_bits=BUS_WIDTHS[idx[2]],
            bus_freq_mhz=BUS_FREQS[idx[3]],
            max_burst_beats=MAX_BURSTS[idx[4]],
            ingress_fifo_depth=FIFO_DEPTHS[idx[5]],
            cim_num_macros=CIM_MACROS[idx[6]],
            split_rw_channels=bool(idx[7] >= 1),
        )

    class _BusProblem(ElementwiseProblem):  # type: ignore[misc]
        def __init__(self) -> None:
            super().__init__(n_var=8, n_obj=3, xl=np.zeros(8, dtype=np.int64), xu=xu, vtype=int)

        def _evaluate(self, x: NDArray[Any], out: dict[str, Any], *args: Any, **kwargs: Any) -> None:
            dp = _from_int_vec(x)
            rec = evaluator.evaluate(dp)
            records.append(rec)
            out["F"] = [
                -rec.throughput_gbps,
                rec.normalized_cost,
                rec.cpu_p99_ns,
            ]

    pop_size = 20 if budget >= 40 else (12 if budget >= 20 else max(4, budget // 2))
    n_gen = max(2, (budget + pop_size - 1) // pop_size)

    if initial_seeds:
        rng = np.random.default_rng(seed)
        seed_rows = [
            [
                TOPOLOGIES.index(dp.topology),
                ARBITERS.index(dp.arbiter),
                BUS_WIDTHS.index(dp.bus_width_bits),
                BUS_FREQS.index(dp.bus_freq_mhz),
                MAX_BURSTS.index(dp.max_burst_beats),
                FIFO_DEPTHS.index(dp.ingress_fifo_depth),
                CIM_MACROS.index(dp.cim_num_macros),
                1 if dp.split_rw_channels else 0,
            ]
            for dp in initial_seeds[:pop_size]
        ]
        init_pop = np.array(seed_rows, dtype=np.int64)
        if len(init_pop) < pop_size:
            extra = np.column_stack([rng.integers(0, xu[k] + 1, size=pop_size - len(init_pop)) for k in range(8)])
            init_pop = np.vstack([init_pop, extra])
        algo = NSGA2(
            pop_size=pop_size,
            sampling=init_pop,
            crossover=SBX(prob=0.9, eta=15, vtype=float, repair=RoundingRepair()),
            mutation=PM(prob=0.9, eta=20, vtype=float, repair=RoundingRepair()),
            eliminate_duplicates=False,
        )
    else:
        algo = NSGA2(
            pop_size=pop_size,
            sampling=IntegerRandomSampling(),
            crossover=SBX(prob=0.9, eta=15, vtype=float, repair=RoundingRepair()),
            mutation=PM(prob=0.9, eta=20, vtype=float, repair=RoundingRepair()),
            eliminate_duplicates=False,
        )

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
    """Real BoTorch SingleTaskGP + qLogNEHVI over mixed one-hot discrete candidates."""
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)

            records: list[EvalRecord] = []
            observed_keys: set[tuple[Any, ...]] = set()
            n_init_eff = min(n_init, budget)
            sampler = qmc.Sobol(d=8, scramble=True, seed=seed)
            n_pow2 = 1
            while n_pow2 < n_init_eff:
                n_pow2 *= 2
            init_x = sampler.random(n_pow2)[:n_init_eff]

            train_x_list: list[list[float]] = []

            init_dps = [DesignPoint.from_unit_vector([float(v) for v in row]) for row in init_x]
            for rec in evaluator.evaluate_batch(init_dps):
                records.append(rec)
                observed_keys.add(rec.design.key())
                train_x_list.append(rec.design.to_mixed_vector())

            # Pre-generate a deterministic discrete candidate pool from the true mixed space
            pool_sampler = qmc.Sobol(d=8, scramble=True, seed=seed + 997)
            pool_raw = pool_sampler.random(512)
            pool_dps: list[DesignPoint] = []
            pool_seen: set[tuple[Any, ...]] = set()
            for row in pool_raw:
                dp = DesignPoint.from_unit_vector([float(v) for v in row])
                k = dp.key()
                if k not in pool_seen:
                    pool_seen.add(k)
                    pool_dps.append(dp)

            ref_point = torch.tensor([-0.1, -0.1, -0.1], dtype=torch.double)
            batch_q = 8
            while len(records) < budget:
                cur_q = min(batch_q, budget - len(records))
                train_x = torch.tensor(train_x_list, dtype=torch.double)

                # Empirical min-max normalization over observed records (no arbitrary truncation)
                tps = [r.throughput_gbps for r in records]
                costs = [r.normalized_cost for r in records]
                lats = [r.cpu_p99_ns for r in records]
                tp_lo, tp_hi = min(tps), max(max(tps), min(tps) + 1e-6)
                c_lo, c_hi = min(costs), max(max(costs), min(costs) + 1e-6)
                l_lo, l_hi = min(lats), max(max(lats), min(lats) + 1e-6)
                train_y = torch.tensor(
                    [
                        [
                            (r.throughput_gbps - tp_lo) / (tp_hi - tp_lo),
                            1.0 - (r.normalized_cost - c_lo) / (c_hi - c_lo),
                            1.0 - (r.cpu_p99_ns - l_lo) / (l_hi - l_lo),
                        ]
                        for r in records
                    ],
                    dtype=torch.double,
                )

                unseen_dps = [dp for dp in pool_dps if dp.key() not in observed_keys][:256]
                if len(unseen_dps) < cur_q:
                    unseen_dps = pool_dps[: max(cur_q, 64)]
                cand_tensor = torch.tensor(
                    [dp.to_mixed_vector() for dp in unseen_dps],
                    dtype=torch.double,
                ).unsqueeze(1)

                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    model = SingleTaskGP(train_x, train_y)
                    mll = ExactMarginalLogLikelihood(model.likelihood, model)
                    fit_gpytorch_mll(mll, optimizer_kwargs={"options": {"maxiter": 25}})
                    mc_sampler = SobolQMCNormalSampler(sample_shape=torch.Size([16]))
                    acq = qLogNoisyExpectedHypervolumeImprovement(
                        model=model,
                        ref_point=ref_point,
                        X_baseline=train_x,
                        prune_baseline=True,
                        sampler=mc_sampler,
                    )
                    with torch.no_grad():
                        scores = acq(cand_tensor).detach().cpu().numpy()

                top_indices = np.argsort(-scores)[:cur_q]
                batch_dps = [unseen_dps[int(idx)] for idx in top_indices]
                for rec in evaluator.evaluate_batch(batch_dps):
                    records.append(rec)
                    observed_keys.add(rec.design.key())
                    train_x_list.append(rec.design.to_mixed_vector())

            return records
    finally:
        torch.set_num_threads(prev_threads)
