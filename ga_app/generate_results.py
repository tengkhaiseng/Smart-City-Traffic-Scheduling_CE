"""Run the full experiment (30 runs per junction) and save the CSV files in data/.

    python -m ga_app.generate_results
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import pandas as pd

from ga_app import ga_traffic as ga


def main(workers=4):
    single, multi = [], []
    with ProcessPoolExecutor(workers) as pool:
        for junction in (1, 2):
            runs = list(pool.map(partial(run_one, ga.run_single_ga, junction), ga.SEEDS))
            single.append(ga.single_tables(junction, ga.SEEDS, runs))
            runs = list(pool.map(partial(run_one, ga.run_nsga2, junction), ga.SEEDS))
            multi.append(ga.multi_tables(junction, ga.SEEDS, runs))
            print(f"Junction {junction} finished")

    tables = dict(zip(["ga_single_runs", "ga_single_convergence"], zip(*single)))
    tables.update(zip(["ga_multi_runs", "ga_multi_convergence", "ga_pareto_plans"], zip(*multi)))
    tables = {name: pd.concat(parts, ignore_index=True) for name, parts in tables.items()}

    s = tables["ga_single_runs"].groupby("Junction")
    m = tables["ga_multi_runs"].groupby("Junction")
    tables["ga_summary"] = pd.DataFrame({
        "Runs": s.size(),
        "Existing_Delay": [ga.existing_objectives(j)[0] for j in (1, 2)],
        "Best_Delay": s["Best_Delay"].min(), "Mean_Delay": s["Best_Delay"].mean(),
        "Worst_Delay": s["Best_Delay"].max(), "Std_Delay": s["Best_Delay"].std(),
        "Mean_Reduction_pct": s["Reduction_pct"].mean(),
        "Mean_Accuracy_Gap_pct": s["Accuracy_Gap_pct"].mean(),
        "Mean_Convergence_Generation": s["Convergence_Generation"].mean(),
        "Mean_Time_s": s["Time_s"].mean(),
        "Mean_Hypervolume": m["Hypervolume"].mean(), "Std_Hypervolume": m["Hypervolume"].std(),
        "Mean_Pareto_Plans": m["Pareto_Plans"].mean(),
        "Mean_Multi_Time_s": m["Time_s"].mean()}).reset_index()

    for name, table in tables.items():
        table.to_csv(ga.DATA_DIR / f"{name}.csv", index=False)
    print(tables["ga_summary"].T.to_string())


def run_one(algorithm, junction, seed):
    return algorithm(junction, seed=seed)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 4)
