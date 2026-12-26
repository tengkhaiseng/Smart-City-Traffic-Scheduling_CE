"""Saved ABC results (30 runs), so the ABC page opens at once with the default settings.

The files are created by:  python generate_comparison.py
"""
from pathlib import Path

import pandas as pd

RESULTS = Path(__file__).with_name("results")
GREENS = ["NB", "SB", "WB", "EB"]
DEFAULTS = {"Junction 1": ("Junction 1", 2, 1800, 8, 45, 60, 180),
            "Junction 2": ("Junction 2", 3, 1800, 8, 45, 60, 180)}


def is_default(cfg):
    return cfg == DEFAULTS[cfg[0]] and (RESULTS / "abc_pareto_plans.csv").is_file()


def _read(name, junction):
    df = pd.read_csv(RESULTS / f"{name}.csv")
    return df[df["Junction"] == int(junction[-1])]


def single(junction, runs):
    """(plans, delays, best-so-far curves, times) of the first `runs` runs."""
    table = _read("abc_single_runs", junction).head(runs)
    curves = _read("abc_single_convergence", junction).pivot(
        index="Run", columns="Iteration", values="Best_Delay").to_numpy()[:runs]
    return (table[GREENS].to_numpy(), table["Best_Delay"].to_numpy(), curves,
            table["Time_s"].to_numpy())


def pareto(junction, run):
    """(plans, objective values) of one multi-objective run."""
    table = _read("abc_pareto_plans", junction)
    table = table[table["Run"] == run]
    return table[GREENS].to_numpy(), table[["Average_Delay", "Worst_Delay"]].to_numpy()


def multi_runs(junction):
    return _read("abc_multi_runs", junction)
