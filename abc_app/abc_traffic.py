import csv
import time
from pathlib import Path
import numpy as np

# =====================================================================================
# INTERSECTION DATA: two four-leg junctions in Dhahran, Saudi Arabia (evening peak)
# Source: Jamal, Rahman, Al-Ahmadi, Ullah & Zahid (2020), "Intelligent Intersection Control
#         for Delay Optimization: Using Meta-Heuristic Search Algorithms",
#         Sustainability 12(5), 1896, Table 1. https://doi.org/10.3390/su12051896
# Phases: 1 = northbound, 2 = southbound, 3 = westbound, 4 = eastbound
# =====================================================================================
DATA_FILE = Path(__file__).with_name("dhahran_traffic_signal_data.csv")

# ASSUMPTIONS: the paper does not publish lane counts or saturation flow. These values make
# our delay for the existing timing close to the delay reported in the paper (see below).
SAT_FLOW_PER_LANE = 1800                       # veh/h per lane
LANES = {"Junction 1": 2, "Junction 2": 3}     # lanes per approach, traffic spread evenly

PAPER_EXISTING_DELAY = {"Junction 1": 102.5, "Junction 2": 86.5}   # s/veh, paper Table 5

G_MIN, G_MAX = 8, 45                           # min/max green (s), paper Table 3
C_MIN, C_MAX = 60, 180                         # min/max cycle (s), paper Table 3
T = 0.25                                       # analysis period (h): our assumption


def load_junctions(path=DATA_FILE):
    """Read the CSV: total flow, existing green and lost time of each approach (= phase)."""
    data = {}
    with open(path, newline="", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            j = data.setdefault(f"Junction {row['intersection']}",
                                {"flow": [], "green": [], "lost": []})
            j["flow"].append(sum(float(row[k] or 0) for k in
                                 ("through_veh_h", "left_veh_h", "right_veh_h")))
            j["green"].append(float(row["green_s"]))
            j["lost"].append(float(row["all_red_s"]) + float(row["yellow_s"]))
    return data


JUNCTIONS = load_junctions()


def use_junction(name):
    """Load one junction into the model."""
    global FLOW, SAT_FLOW, EXISTING_GREEN, L
    j = JUNCTIONS[name]
    FLOW = np.array(j["flow"])                             # veh/h per approach
    SAT_FLOW = np.full(len(FLOW), float(SAT_FLOW_PER_LANE * LANES[name]))
    EXISTING_GREEN = np.array(j["green"])
    L = sum(j["lost"])                                     # total lost time per cycle (s)


use_junction("Junction 1")


def approach_delay(g):
    """Average control delay of each approach (s/veh), for one plan or an array of plans.

    HCM 2000 signalized-intersection delay model, d = d1 + d2:
      d1 = uniform delay (Webster's first term)
      d2 = incremental / overflow delay (time-dependent form from Akcelik, 1981),
           which stays valid when the degree of saturation X >= 1 (oversaturated).
    """
    g = np.asarray(g, float)
    C = g.sum(axis=-1, keepdims=True) + L      # cycle length (s)
    lam = g / C                                # green ratio g/C
    cap = SAT_FLOW * lam                       # capacity (veh/h)
    X = FLOW / cap                             # degree of saturation
    d1 = 0.5 * C * (1 - lam) ** 2 / (1 - np.minimum(1, X) * lam)
    d2 = 900 * T * ((X - 1) + np.sqrt((X - 1) ** 2 + 4 * X / (cap * T)))  # k=0.5, I=1
    return d1 + d2


def control_delay(g):
    """Flow-weighted average control delay of the whole junction (s/veh)."""
    return (FLOW * approach_delay(g)).sum(axis=-1) / FLOW.sum()


def average_delay(g):
    """Objective for ABC: control delay plus a penalty if the cycle is outside its limits."""
    delay = control_delay(g)
    C = np.sum(g) + L
    return delay + 100 * (max(0, C - C_MAX) + max(0, C_MIN - C))


def webster_baseline():
    """Webster fixed-time plan. If the junction is oversaturated (Y >= ~0.9),
    Webster's optimum cycle does not exist, so the maximum cycle is used."""
    y = FLOW / SAT_FLOW
    Y = y.sum()
    c0 = (1.5 * L + 5) / (1 - Y) if Y < 0.9 else C_MAX
    c0 = np.clip(c0, C_MIN, C_MAX)
    return np.clip((c0 - L) * y / Y, G_MIN, G_MAX)


# ---------------- Artificial Bee Colony ----------------
def abc(f, dim=len(FLOW), lb=G_MIN, ub=G_MAX, SN=20, limit=None, max_evals=4000, seed=None):
    rng = np.random.default_rng(seed)
    limit = limit or SN * dim
    X = rng.uniform(lb, ub, (SN, dim))       # food sources = timing plans
    F = np.array([f(x) for x in X])
    evals = SN
    trial = np.zeros(SN, int)
    b = F.argmin()
    best_x, best_f = X[b].copy(), F[b]
    history = []

    def try_update(i):
        nonlocal evals
        k = rng.choice([j for j in range(SN) if j != i])     # random partner
        j = rng.integers(dim)                                 # one random dimension
        v = X[i].copy()
        v[j] += rng.uniform(-1, 1) * (X[i, j] - X[k, j])      # v_ij = x_ij + phi(x_ij - x_kj)
        v = np.clip(v, lb, ub)
        fv = f(v)
        evals += 1
        if fv < F[i]:                                         # greedy selection
            X[i], F[i], trial[i] = v, fv, 0
        else:
            trial[i] += 1

    while evals < max_evals:
        for i in range(SN):                                   # employed bee phase
            try_update(i)
        fit = 1 / (1 + F)
        for i in rng.choice(SN, SN, p=fit / fit.sum()):       # onlooker bee phase
            try_update(i)
        b = F.argmin()                                        # memorise best
        if F[b] < best_f:
            best_x, best_f = X[b].copy(), F[b]
        i = trial.argmax()                                    # scout bee phase
        if trial[i] > limit:
            X[i] = rng.uniform(lb, ub, dim)
            F[i] = f(X[i])
            evals += 1
            trial[i] = 0
        history.append(best_f)
    return best_x, best_f, history


def describe(name, g):
    g = np.asarray(g, float)
    C = g.sum() + L
    X = FLOW / (SAT_FLOW * g / C)
    print(f"{name:<18} greens={np.round(g, 1)}, cycle={C:.1f}s, "
          f"max X={X.max():.2f}, delay={control_delay(g):.2f}s/veh")


def run_junction(name, runs=30):
    use_junction(name)
    Y = (FLOW / SAT_FLOW).sum()
    print(f"\n===== {name}: flow ratio Y = {Y:.3f} "
          f"({'OVERSATURATED' if Y >= 1 else 'undersaturated'}) =====")

    # Existing timing may break the limits above, so delays are shown without the penalty.
    describe("Existing timing:", EXISTING_GREEN)
    ours, paper = control_delay(EXISTING_GREEN), PAPER_EXISTING_DELAY[name]
    print(f"  model check: paper reports {paper} s/veh for the existing timing "
          f"({100 * (ours / paper - 1):+.1f}%)")
    describe("Webster baseline:", webster_baseline())

    results, plans, times = [], [], []
    for seed in range(runs):
        t = time.perf_counter()
        x, fx, hist = abc(average_delay, seed=seed)
        times.append(time.perf_counter() - t)
        results.append(fx)
        plans.append(x)
    results = np.array(results)
    best = plans[results.argmin()]
    describe("ABC best plan:", best)
    for label, g in (("existing", EXISTING_GREEN), ("Webster", webster_baseline())):
        print(f"  ABC delay vs {label}: {100 * (control_delay(best) / control_delay(g) - 1):+.1f}%")
    print(f"ABC over {runs} runs: best={results.min():.3f} mean={results.mean():.3f} "
          f"std={results.std():.4f} worst={results.max():.3f} time/run={np.mean(times):.2f}s")


if __name__ == "__main__":
    for junction in JUNCTIONS:
        run_junction(junction)
