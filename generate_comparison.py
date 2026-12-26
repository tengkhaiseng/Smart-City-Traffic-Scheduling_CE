"""Run all four algorithms on ONE computer and save the files for the Comparison page.

    python generate_comparison.py

Every algorithm does 30 single-objective and 30 multi-objective runs per junction, with the
same seeds as on its own page, so the delays match those pages. Run times are measured here
because the times saved by each member come from different computers. The two junctions run
at the same time, one process each. ABC's own result files are written as well.
"""
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from abc_app import abc_multiobjective, abc_traffic
from es_app.algorithms import multi_objective_es, single_objective_es, traffic_model
from ga_app import ga_traffic as model          # shared delay model and metrics
from pso_app import pso_baseline

OUT = Path(__file__).with_name("comparison")
ABC_OUT = Path(__file__).parent / "abc_app" / "results"
SEEDS = {"ABC": range(30), "GA": range(42, 72), "ES": range(42, 72), "PSO": range(30)}
GREENS = model.APPROACHES


# Each function returns (green times, best-so-far delays, evaluations at each of those points)
def abc_single(j, seed):
    abc_traffic.use_junction(f"Junction {j}")
    x, _, history = abc_traffic.abc(abc_traffic.average_delay, seed=seed)
    return x, history, 20 + 40 * np.arange(1, len(history) + 1)


def ga_single(j, seed):
    r = model.run_single_ga(j, seed=seed)
    return r["plan"], r["history"]["Best_Delay"], r["history"]["Evaluations"]


def es_single(j, seed):
    r = single_objective_es.evolution_strategy(
        model.junction_data(j)[0], seed=seed, saturation_flow=traffic_model.get_saturation_flow(j))
    return r["best_solution"], r["history"]["Best_Fitness"], r["history"]["Evaluations"]


def pso_single(j, seed):
    q, s, _, _ = PSO_DATA[j]
    x, _, history, _, _ = pso_baseline.run_pso(q, s, seed=seed)
    return x, history, 40 + 40 * np.arange(1, len(history) + 1)


# Each function returns the green times of the Pareto plans
def abc_multi(j, seed):
    abc_traffic.use_junction(f"Junction {j}")
    return abc_multiobjective.moabc(seed=seed)[0]


def ga_multi(j, seed):
    return model.run_nsga2(j, seed=seed)["plans"]


def es_multi(j, seed):
    return multi_objective_es.multi_objective_evolution_strategy(
        model.junction_data(j)[0], seed=seed,
        saturation_flow=traffic_model.get_saturation_flow(j))["pareto_solutions"]


def pso_multi(j, seed):
    q, s, _, _ = PSO_DATA[j]
    return pso_baseline.run_mopso(q, s, *model.existing_objectives(j), seed=seed)[0]


PSO_DATA = {j: pso_baseline.get_intersection_data(pso_baseline.load_traffic_data(
    str(Path(pso_baseline.BASE) / "dhahran_traffic_signal_data.csv")), j) for j in (1, 2)}
SINGLE = {"ABC": abc_single, "GA": ga_single, "ES": es_single, "PSO": pso_single}
MULTI = {"ABC": abc_multi, "GA": ga_multi, "ES": es_multi, "PSO": pso_multi}


def timed(function, *args):
    start = time.perf_counter()
    result = function(*args)
    return result, time.perf_counter() - start


def run_junction(j):
    single, curves, multi, plans = [], [], [], []
    existing = model.existing_objectives(j)
    for run in range(1, 31):                    # the algorithms take turns, for fair timing
        for name in SINGLE:
            key = {"Algorithm": name, "Junction": j, "Run": run, "Seed": SEEDS[name][run - 1]}
            (x, history, evals), seconds = timed(SINGLE[name], j, key["Seed"])
            history, evals = np.asarray(history, float), np.asarray(evals, int)
            average, worst = model.objectives(x, j)
            hit = model.convergence_generation(history)
            first = 0 if name in ("GA", "ES") else 1    # GA and ES also record generation 0
            single.append({**key, "Best_Delay": average, "Worst_Approach_Delay": worst,
                           "Reduction_pct": model.percent_reduction(existing[0], average),
                           "Accuracy_Gap_pct": model.accuracy_gap(average, j),
                           "Convergence_Generation": hit + first,
                           "Convergence_Evaluations": evals[hit], "Time_s": seconds,
                           **dict(zip(GREENS, x)), "Cycle_s": model.cycle_length(x)})
            curves.append(pd.DataFrame({
                **key, "Iteration": np.arange(len(history)) + first, "Evaluations": evals,
                "Best_Delay": history}))

            X, seconds = timed(MULTI[name], j, key["Seed"])
            F = model.objectives(X, j)
            X, F = X[F[:, 0].argsort()], F[F[:, 0].argsort()]
            multi.append({**key, "Hypervolume": model.hypervolume(F, j), "Pareto_Plans": len(F),
                          "Lowest_Average_Delay": F[:, 0].min(), "Lowest_Worst_Delay": F[:, 1].min(),
                          "Time_s": seconds})
            plans.append(pd.DataFrame({**key, **dict(zip(GREENS, X.T)),
                                       "Cycle_s": model.cycle_length(X),
                                       "Average_Delay": F[:, 0], "Worst_Delay": F[:, 1]}))
    return pd.DataFrame(single), pd.concat(curves), pd.DataFrame(multi), pd.concat(plans)


def main():
    with ProcessPoolExecutor(2) as pool:
        parts = list(pool.map(run_junction, (1, 2)))
    names = ("single_runs", "single_convergence", "multi_runs", "pareto_plans")
    single, curves, multi, plans = (pd.concat(p, ignore_index=True) for p in zip(*parts))
    for folder in (OUT, ABC_OUT):
        folder.mkdir(exist_ok=True)
    for name, table in zip(names, (single, curves, multi, plans)):
        own = table[table["Algorithm"] == "ABC"].drop(columns="Algorithm")
        own.to_csv(ABC_OUT / f"abc_{name}.csv", index=False)
        if name == "single_convergence":        # the Comparison page only needs the mean curve
            table = table.groupby(["Algorithm", "Junction", "Iteration"], as_index=False).agg(
                Evaluations=("Evaluations", "first"), Best_Delay=("Best_Delay", "mean"),
                Runs=("Run", "size"))
        table.to_csv(OUT / f"{name}.csv", index=False)
    keys = ["Junction", "Algorithm"]
    print(single.groupby(keys)[["Best_Delay", "Convergence_Evaluations", "Time_s"]].mean())
    print(multi.groupby(keys)[["Hypervolume", "Pareto_Plans", "Lowest_Worst_Delay", "Time_s"]].mean())


if __name__ == "__main__":
    main()
