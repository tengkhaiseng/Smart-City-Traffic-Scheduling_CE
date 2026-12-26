"""Multi-objective Artificial Bee Colony (MOABC) for the Dhahran junctions.

Objective 1 (minimise): average control delay over all vehicles (s/veh)  -> efficiency
Objective 2 (minimise): delay of the worst approach (s/veh)              -> fairness
                        (no approach should wait much longer than the others)

Max degree of saturation X was tested as objective 2 first, but at these junctions it
hardly conflicts with average delay, so there was almost no trade-off to study.

The result is a Pareto front: plans where one objective cannot be improved without
making the other one worse. Data and delay model come from abc_traffic.py.
"""
import csv
import time
import numpy as np
from abc_app import abc_traffic as m


def objectives(G):
    """Return [average delay, worst approach delay] for one plan (4,) or many plans (n, 4)."""
    return np.stack([m.control_delay(G), m.approach_delay(G).max(axis=-1)], axis=-1)


def repair(g):
    """Keep greens within limits, then shrink or stretch them to meet the cycle limits."""
    g = np.clip(g, m.G_MIN, m.G_MAX)
    extra = g - m.G_MIN
    room = m.C_MAX - m.L - m.G_MIN * len(g)
    if extra.sum() > room:
        g = m.G_MIN + extra * room / extra.sum()
    short = m.C_MIN - m.L - g.sum()
    if short > 0:
        spare = m.G_MAX - g
        g = g + spare * short / spare.sum()
    return g


def dominates(a, b):
    return np.all(a <= b) and np.any(a < b)


def pareto_mask(F):
    """True for the non-dominated rows of a two-objective array."""
    keep = np.zeros(len(F), bool)
    best = np.inf
    for i in np.lexsort((F[:, 1], F[:, 0])):
        if F[i, 1] < best - 1e-12:
            keep[i], best = True, F[i, 1]
    return keep


def crowding(F):
    """Crowding distance (as in NSGA-II): larger = less crowded part of the front."""
    d = np.zeros(len(F))
    for k in range(F.shape[1]):
        o = np.argsort(F[:, k])
        d[o[0]] = d[o[-1]] = np.inf
        span = F[o[-1], k] - F[o[0], k]
        if len(F) > 2 and span > 0:
            d[o[1:-1]] += (F[o[2:], k] - F[o[:-2], k]) / span
    return d


def moabc(SN=40, max_evals=12000, archive_size=40, limit=None, MR=0.5, seed=None):
    """Return (plans, objective values) of the Pareto archive, sorted by delay."""
    rng = np.random.default_rng(seed)
    dim = len(m.FLOW)
    limit = limit or SN * dim

    def new_source():
        return repair(rng.uniform(m.G_MIN, m.G_MAX, dim))

    X = np.array([new_source() for _ in range(SN)])       # food sources = timing plans
    F = objectives(X)
    trial = np.zeros(SN, int)
    evals = SN
    mask = pareto_mask(F)
    AX, AF = X[mask].copy(), F[mask].copy()               # external Pareto archive

    def neighbour(x, guide):
        # Change several greens at once (modified ABC), because the greens must move
        # together to stay on the Pareto front.
        j = rng.random(dim) < MR
        j[rng.integers(dim)] = True
        v = x.copy()
        v[j] += rng.uniform(-1, 1, j.sum()) * (x[j] - guide[j])
        # If all plans share a green time, the step above is zero and that green would stay
        # frozen, so now and then add a small random change (standard deviation 1 s).
        if rng.random() < 0.2:
            v += rng.normal(0, 1, dim)
        return repair(v)

    def try_update(i, v):
        nonlocal evals
        fv = objectives(v)
        evals += 1
        # Pareto greedy selection; if neither plan dominates, keep one at random
        if dominates(fv, F[i]) or (not dominates(F[i], fv) and rng.random() < 0.5):
            X[i], F[i], trial[i] = v.copy(), fv, 0
        else:
            trial[i] += 1
        return v, fv

    while evals < max_evals:
        tried = []
        for i in range(SN):                               # employed bees: random partner
            k = rng.choice([j for j in range(SN) if j != i])
            tried.append(try_update(i, neighbour(X[i], X[k])))
        cd = crowding(AF)                                 # onlooker bees: search around
        for _ in range(SN):                               # less crowded archive plans
            a, b = rng.integers(len(AF), size=2)
            lead = a if cd[a] >= cd[b] else b
            # Step size follows the distance between archive plans, so the search
            # becomes finer as the archive closes in on the front.
            guide = AX[rng.integers(len(AX))] if len(AX) > 1 else X[rng.integers(SN)]
            tried.append(try_update(rng.integers(SN), neighbour(AX[lead], guide)))
        i = trial.argmax()                                # scout bee
        if trial[i] > limit:
            X[i] = new_source()
            F[i] = objectives(X[i])
            trial[i] = 0
            evals += 1
            tried.append((X[i].copy(), F[i].copy()))

        AX = np.vstack([AX, [t[0] for t in tried]])       # update the archive
        AF = np.vstack([AF, [t[1] for t in tried]])
        mask = pareto_mask(AF)
        AX, AF = AX[mask], AF[mask]
        while len(AF) > archive_size:                     # drop the most crowded plan
            worst = crowding(AF).argmin()
            AX, AF = np.delete(AX, worst, 0), np.delete(AF, worst, 0)

    o = AF[:, 0].argsort()
    return AX[o], AF[o]


# ---------------- Quality measures ----------------
def hypervolume(F, ref):
    """Area dominated by the front, up to the reference point (larger = better)."""
    F = F[np.all(F < ref, axis=1)]
    if len(F) == 0:
        return 0.0
    F = F[pareto_mask(F)]
    F = F[F[:, 0].argsort()]
    right = np.append(F[1:, 0], ref[0])
    return float(((right - F[:, 0]) * (ref[1] - F[:, 1])).sum())


def brute_force_front():
    """Reference front, used only to validate MOABC: test every plan on a 1 s grid, then
    finer grids (0.25 s, then 0.1 s) around the best plans found."""
    def best(G):
        C = G.sum(axis=1) + m.L
        G = G[(C >= m.C_MIN - 1e-9) & (C <= m.C_MAX + 1e-9)]
        F = objectives(G)
        mask = pareto_mask(F)
        return G[mask], F[mask]

    n = len(m.FLOW)
    axis = np.arange(m.G_MIN, m.G_MAX + 0.5, 1.0)
    G, F = best(np.array(np.meshgrid(*[axis] * n)).reshape(n, -1).T)
    for fine in (np.linspace(-1, 1, 9), np.linspace(-0.2, 0.2, 5)):
        D = np.array(np.meshgrid(*[fine] * n)).reshape(n, -1).T
        parts = [best(np.clip(g + D, m.G_MIN, m.G_MAX)) for g in G]
        G, F = best(np.vstack([q[0] for q in parts]))
    o = F[:, 0].argsort()
    return G[o], F[o]


def compromise(F):
    """Index of the plan closest to the ideal point after scaling both objectives 0-1."""
    span = np.ptp(F, axis=0)
    Z = (F - F.min(axis=0)) / np.where(span > 0, span, 1)
    return int(np.hypot(Z[:, 0], Z[:, 1]).argmin())


def run_junction(name, runs=10):
    m.use_junction(name)
    _, ref_front = brute_force_front()
    ref = ref_front.max(axis=0) + 0.1 * np.ptp(ref_front, axis=0)
    hv_ref = hypervolume(ref_front, ref)
    fronts, ratios, times = [], [], []
    for seed in range(runs):
        t = time.perf_counter()
        fronts.append(moabc(seed=seed))
        times.append(time.perf_counter() - t)
        ratios.append(hypervolume(fronts[-1][1], ref) / hv_ref)
    ratios = np.array(ratios)
    X, F = fronts[int(np.argsort(ratios)[len(ratios) // 2])]   # median run, not the best

    plans = {
        "Existing timing": m.EXISTING_GREEN,
        "Webster": m.webster_baseline(),
        "MOABC lowest delay": X[0],
        "MOABC compromise": X[compromise(F)],
        "MOABC lowest worst": X[-1],
    }
    print(f"\n===== {name}: {len(F)} Pareto plans =====")
    print(f"{'Plan':<20}{'greens (s)':<28}{'cycle':>7}{'average':>9}{'worst':>8}")
    for label, g in plans.items():
        d, x = objectives(g)
        greens = " / ".join(f"{v:.1f}" for v in g)
        print(f"{label:<20}{greens:<28}{np.sum(g) + m.L:>7.1f}{d:>9.2f}{x:>8.2f}")
    print(f"Hypervolume vs brute force over {runs} runs: mean={100 * ratios.mean():.2f}% "
          f"worst={100 * ratios.min():.2f}% std={100 * ratios.std():.3f}%  "
          f"time/run={np.mean(times):.2f}s")
    return X, F, ref_front, {k: objectives(g) for k, g in plans.items()}


def plot(results, path="pareto_front.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(results), figsize=(6 * len(results), 4.8))
    for ax, (name, (X, F, ref_front, pts)) in zip(np.atleast_1d(axes), results.items()):
        ax.plot(*ref_front.T, color="0.6", lw=1.5, label="Brute-force reference")
        ax.scatter(*F.T, s=16, color="#2a78d6", label="MOABC plans", zorder=3)
        for label, marker, color in (("Existing timing", "X", "#c0392b"),
                                     ("Webster", "s", "#d98200"),
                                     ("MOABC compromise", "*", "#111111")):
            ax.scatter(*pts[label], s=170 if marker == "*" else 80, marker=marker,
                       color=color, label=label, zorder=4)
        ax.set(title=name, xlabel="Average delay (s/veh)",
               ylabel="Worst approach delay (s/veh)")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.suptitle("Dhahran junctions: average delay vs worst approach delay (lower is better on both)")
    fig.tight_layout()
    fig.savefig(path, dpi=160)


def save_csv(results, path="pareto_plans.csv"):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["junction", "green_nb", "green_sb", "green_wb", "green_eb", "cycle_s", "average_delay_s", "worst_approach_delay_s"])
        for name, (X, F, _, _) in results.items():
            for g, f in zip(X, F):
                w.writerow([name, *np.round(g, 2), round(g.sum() + m.L, 2), *np.round(f, 4)])


if __name__ == "__main__":
    results = {j: run_junction(j) for j in m.JUNCTIONS}
    plot(results)
    save_csv(results)
    print("\nSaved pareto_front.png and pareto_plans.csv")
