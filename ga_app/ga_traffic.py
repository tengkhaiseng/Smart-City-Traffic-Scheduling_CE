"""Traffic signal timing with a Genetic Algorithm (GA) and NSGA-II.

This file holds the traffic model, both algorithms and the metrics.
It has no Streamlit code, so other scripts can import it.
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent / "data"

# ==================================================
# SHARED GROUP SETTINGS (same for ABC, GA, ES, PSO)
# ==================================================
APPROACHES = ["NB", "SB", "WB", "EB"]
LANES = {1: 2, 2: 3}              # lanes PER APPROACH (assumption)
SAT_FLOW_PER_LANE = 1800.0        # veh/h per lane (assumption)
MIN_GREEN, MAX_GREEN = 8, 45      # seconds
MIN_CYCLE, MAX_CYCLE = 60, 180    # seconds
LOST_TIME_PER_PHASE = 5           # 2 s all-red + 3 s yellow
LOST_TIME = 4 * LOST_TIME_PER_PHASE
T = 0.25                          # analysis period (hours)

REFERENCE_DELAY = {1: 57.50625, 2: 47.27080}   # group reference for the accuracy gap

# ==================================================
# GA SETTINGS
# ==================================================
N_GENES = 4                       # one green time per approach
POP_SIZE = 40
SINGLE_GENERATIONS = 100          # 40 x 100 = 4,000 evaluations
MULTI_GENERATIONS = 300           # 40 x 300 = 12,000 evaluations
CROSSOVER_PROB = 0.8
MUTATION_PROB = 0.1
SEEDS = range(42, 72)             # 30 independent runs


# ==================================================
# DATA
# ==================================================
def load_traffic():
    """Read the CSV. Blank volumes mean that movement does not exist, so they are 0."""
    df = pd.read_csv(DATA_DIR / "dhahran_traffic_signal_data.csv")
    turns = ["through_veh_h", "left_veh_h", "right_veh_h"]
    df[turns] = df[turns].fillna(0)
    df["volume_veh_h"] = df[turns].sum(axis=1)
    return df


TRAFFIC = load_traffic()


def junction_data(junction):
    """Return (volumes, saturation flow per approach, existing greens) in NB, SB, WB, EB order."""
    rows = TRAFFIC[TRAFFIC["intersection"] == junction].set_index("approach").loc[APPROACHES]
    return (rows["volume_veh_h"].to_numpy(float),
            LANES[junction] * SAT_FLOW_PER_LANE,
            rows["green_s"].to_numpy(float))


# ==================================================
# HCM 2000 DELAY MODEL: d = d1 + d2
# ==================================================
def cycle_length(greens):
    return np.sum(greens, axis=-1) + LOST_TIME


def approach_details(greens, junction):
    """Delay parts of each approach, for one plan (4,) or many plans (n, 4)."""
    volume, sat_flow, _ = junction_data(junction) if np.isscalar(junction) else junction
    g = np.asarray(greens, dtype=float)
    C = g.sum(axis=-1, keepdims=True) + LOST_TIME
    ratio = g / C
    capacity = sat_flow * ratio
    X = volume / capacity                       # degree of saturation
    d1 = 0.5 * C * (1 - ratio) ** 2 / (1 - np.minimum(1, X) * ratio)
    d2 = 900 * T * ((X - 1) + np.sqrt((X - 1) ** 2 + 4 * X / (capacity * T)))
    return capacity, X, d1, d2


def objectives(greens, junction):
    """[average delay weighted by volume, worst approach delay] for one or many plans."""
    data = junction_data(junction) if np.isscalar(junction) else junction
    _, _, d1, d2 = approach_details(greens, data)
    delay = d1 + d2
    return np.stack([(delay * data[0]).sum(axis=-1) / data[0].sum(),
                     delay.max(axis=-1)], axis=-1)


def existing_objectives(junction):
    """Delay of the ORIGINAL timing. It is not repaired, even though it exceeds the limits."""
    return objectives(junction_data(junction)[2], junction)


# ==================================================
# GA OPERATORS
# ==================================================
def repair_junction(g, rng):
    """Repair four green times so each is 8..45 s and cycle is 60..180 s."""
    g = np.clip(np.rint(np.asarray(g, dtype=float)), MIN_GREEN, MAX_GREEN).astype(int)
    target_min, target_max = MIN_CYCLE - LOST_TIME, MAX_CYCLE - LOST_TIME
    while g.sum() < target_min:
        candidates = np.where(g < MAX_GREEN)[0]
        g[int(rng.choice(candidates))] += 1
    while g.sum() > target_max:
        candidates = np.where(g > MIN_GREEN)[0]
        g[int(rng.choice(candidates))] -= 1
    return g


def random_individual(rng):
    return repair_junction(rng.integers(MIN_GREEN, MAX_GREEN + 1, size=N_GENES), rng)


def tournament_select(pop, fitness, rng, k=3):
    ids = rng.integers(0, len(pop), size=k)
    winner = ids[np.argmin([fitness[i] for i in ids])]
    return pop[winner].copy()


def make_child(p1, p2, rng, crossover_prob, mutation_prob):
    child = p1.copy()
    if rng.random() < crossover_prob:                       # one-point crossover
        point = int(rng.integers(1, N_GENES))
        child = np.concatenate([p1[:point], p2[point:]])
    for i in range(N_GENES):                                # random-reset mutation
        if rng.random() < mutation_prob:
            child[i] = int(rng.integers(MIN_GREEN, MAX_GREEN + 1))
    return repair_junction(child, rng)


# ==================================================
# SINGLE-OBJECTIVE GA (one run, one junction)
# ==================================================
def run_single_ga(junction, pop_size=POP_SIZE, generations=SINGLE_GENERATIONS,
                  crossover_prob=CROSSOVER_PROB, mutation_prob=MUTATION_PROB, seed=42):
    start = time.perf_counter()
    rng = np.random.default_rng(seed)
    data = junction_data(junction)
    pop = [random_individual(rng) for _ in range(pop_size)]
    best_x, best_fit, history = None, float("inf"), []

    for gen in range(generations):                          # generation 0 = initial population
        fits = objectives(np.array(pop), data)[:, 0]
        idx = int(np.argmin(fits))
        if fits[idx] < best_fit:
            best_fit, best_x = float(fits[idx]), pop[idx].copy()
        history.append({"Generation": gen, "Evaluations": pop_size * (gen + 1),
                        "Best_Delay": best_fit, "Mean_Delay": float(fits.mean())})

        if gen < generations - 1:
            new_pop = [best_x.copy(), pop[idx].copy()]      # elitism
            while len(new_pop) < pop_size:
                p1 = tournament_select(pop, fits, rng)
                p2 = tournament_select(pop, fits, rng)
                new_pop.append(make_child(p1, p2, rng, crossover_prob, mutation_prob))
            pop = new_pop

    return {"plan": best_x, "delay": best_fit, "history": pd.DataFrame(history),
            "evaluations": pop_size * generations, "time": time.perf_counter() - start}


# ==================================================
# NSGA-II PARTS
# ==================================================
def fast_non_dominated_sort(F):
    no_worse = (F[:, None, :] <= F[None, :, :]).all(axis=2)
    better = (F[:, None, :] < F[None, :, :]).any(axis=2)
    dominated_by = no_worse & better                        # [p, q]: p dominates q
    count = dominated_by.sum(axis=0)
    fronts = [list(np.where(count == 0)[0])]
    while True:
        nxt = []
        for p in fronts[-1]:
            count = count - dominated_by[p]
            nxt.extend(np.where(dominated_by[p] & (count == 0))[0])
        if not nxt:
            return fronts
        fronts.append(nxt)


def crowding_distance(F, front):
    distances = {i: 0.0 for i in front}
    if len(front) <= 2:
        return {i: float("inf") for i in front}
    for obj in range(F.shape[1]):
        ordered = sorted(front, key=lambda i: F[i, obj])
        distances[ordered[0]] = distances[ordered[-1]] = float("inf")
        lo, hi = F[ordered[0], obj], F[ordered[-1], obj]
        if hi == lo:
            continue
        for k in range(1, len(ordered) - 1):
            distances[ordered[k]] += (F[ordered[k + 1], obj] - F[ordered[k - 1], obj]) / (hi - lo)
    return distances


def environmental_selection(F, size):
    """Indices of the survivors: best fronts first, then the least crowded plans."""
    selected = []
    for front in fast_non_dominated_sort(F):
        if len(selected) + len(front) <= size:
            selected.extend(front)
        else:
            cd = crowding_distance(F, front)
            ordered = sorted(front, key=lambda i: cd[i], reverse=True)
            selected.extend(ordered[:size - len(selected)])
            break
    return selected


def rank_population(F):
    """Rank and crowding distance of every plan. Done ONCE per generation."""
    rank, crowd = {}, {}
    fronts = fast_non_dominated_sort(F)
    for r, front in enumerate(fronts):
        crowd.update(crowding_distance(F, front))
        rank.update({i: r for i in front})
    return fronts, rank, crowd


def nsga_tournament(pop, rank, crowd, rng):
    a, b = rng.integers(0, len(pop), size=2)
    if rank[a] != rank[b]:
        return pop[a if rank[a] < rank[b] else b].copy()
    return pop[a if crowd[a] >= crowd[b] else b].copy()


# ==================================================
# MULTI-OBJECTIVE NSGA-II (one run, one junction)
# ==================================================
def run_nsga2(junction, pop_size=POP_SIZE, generations=MULTI_GENERATIONS,
              crossover_prob=CROSSOVER_PROB, mutation_prob=MUTATION_PROB, seed=42):
    start = time.perf_counter()
    rng = np.random.default_rng(seed)
    data = junction_data(junction)
    pop = [random_individual(rng) for _ in range(pop_size)]
    F = objectives(np.array(pop), data)
    history = []

    for gen in range(generations):                          # generation 0 = initial population
        fronts, rank, crowd = rank_population(F)
        history.append({"Generation": gen, "Evaluations": pop_size * (gen + 1),
                        "Best_Average_Delay": float(F[:, 0].min()),
                        "Best_Worst_Delay": float(F[:, 1].min()),
                        "First_Front_Size": len(fronts[0])})

        if gen < generations - 1:
            offspring = []
            while len(offspring) < pop_size:
                p1 = nsga_tournament(pop, rank, crowd, rng)
                p2 = nsga_tournament(pop, rank, crowd, rng)
                offspring.append(make_child(p1, p2, rng, crossover_prob, mutation_prob))
            combined = pop + offspring
            combined_F = np.vstack([F, objectives(np.array(offspring), data)])
            keep = environmental_selection(combined_F, pop_size)
            pop, F = [combined[i] for i in keep], combined_F[keep]

    # Whole-second green times can repeat, so keep each Pareto plan once
    front = np.unique(np.array([pop[i] for i in fast_non_dominated_sort(F)[0]]), axis=0)
    front_F = objectives(front, data)
    order = front_F[:, 0].argsort()
    return {"plans": front[order], "objectives": front_F[order],
            "history": pd.DataFrame(history), "evaluations": pop_size * generations,
            "time": time.perf_counter() - start}


# ==================================================
# METRICS (group definitions)
# ==================================================
def percent_reduction(existing, optimised):
    return (existing - optimised) / existing * 100


def accuracy_gap(delay, junction):
    return (delay - REFERENCE_DELAY[junction]) / REFERENCE_DELAY[junction] * 100


def convergence_generation(best_so_far):
    """First generation whose best delay is within 1% of the final best."""
    b = np.asarray(best_so_far, dtype=float)
    return int(np.argmax(b <= 1.01 * b[-1]))


def hypervolume(F, junction):
    """Area between the front and (1, 1), after dividing by the existing-timing values."""
    P = np.asarray(F, dtype=float) / existing_objectives(junction)
    P = P[(P <= 1).all(axis=1)]
    P = P[np.lexsort((P[:, 1], P[:, 0]))]
    area, y = 0.0, 1.0
    for a, w in P:
        if w < y:
            area += (1 - a) * (y - w)
            y = w
    return area


def balanced_index(F):
    """Plan closest to the ideal point, both objectives equally important."""
    F = np.asarray(F, dtype=float)
    span = np.ptp(F, axis=0)
    Z = (F - F.min(axis=0)) / np.where(span == 0, 1, span)
    return int(np.argmin((Z ** 2).sum(axis=1)))


# ==================================================
# RESULT TABLES (used by generate_results.py and the dashboard)
# ==================================================
def single_tables(junction, seeds, results):
    existing = existing_objectives(junction)[0]
    runs, history = [], []
    for n, (seed, r) in enumerate(zip(seeds, results), 1):
        runs.append({
            "Junction": junction, "Run": n, "Seed": seed, "Best_Delay": r["delay"],
            "Worst_Approach_Delay": objectives(r["plan"], junction)[1],
            "Reduction_pct": percent_reduction(existing, r["delay"]),
            "Accuracy_Gap_pct": accuracy_gap(r["delay"], junction),
            "Convergence_Generation": convergence_generation(r["history"]["Best_Delay"]),
            "Evaluations": r["evaluations"], "Time_s": r["time"],
            **dict(zip(APPROACHES, r["plan"])), "Cycle_s": cycle_length(r["plan"])})
        history.append(r["history"].assign(Junction=junction, Run=n))
    return pd.DataFrame(runs), pd.concat(history, ignore_index=True)


def multi_tables(junction, seeds, results):
    runs, history, plans = [], [], []
    for n, (seed, r) in enumerate(zip(seeds, results), 1):
        F = r["objectives"]
        runs.append({
            "Junction": junction, "Run": n, "Seed": seed,
            "Hypervolume": hypervolume(F, junction), "Pareto_Plans": len(F),
            "Lowest_Average_Delay": F[:, 0].min(), "Lowest_Worst_Delay": F[:, 1].min(),
            "Evaluations": r["evaluations"], "Time_s": r["time"]})
        history.append(r["history"].assign(Junction=junction, Run=n))
        table = pd.DataFrame(r["plans"], columns=APPROACHES)
        table.insert(0, "Junction", junction)
        table.insert(1, "Run", n)
        table.insert(2, "Seed", seed)
        table["Cycle_s"] = cycle_length(r["plans"])
        table["Average_Delay"], table["Worst_Delay"] = F[:, 0], F[:, 1]
        plans.append(table)
    return (pd.DataFrame(runs), pd.concat(history, ignore_index=True),
            pd.concat(plans, ignore_index=True))
