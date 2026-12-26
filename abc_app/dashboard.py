"""ABC page of the group dashboard. Call main() to show it."""
import threading
import time

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from abc_app import abc_multiobjective as mo
from abc_app import abc_traffic as m
from abc_app import saved_results

APPROACHES = ["Northbound", "Southbound", "Westbound", "Eastbound"]
COLORS = {"ABC": "#257de0", "Webster": "#f47230", "Existing": "#00b894"}
INK = "#191919"



# ---------------- Model access ----------------
@st.cache_resource
def model_lock():
    """abc_traffic keeps its settings in module variables, so only one run at a time."""
    return threading.Lock()


def configure(cfg):
    junction, lanes, sat, g_min, g_max, c_min, c_max = cfg
    m.LANES[junction] = lanes
    m.SAT_FLOW_PER_LANE = sat
    m.G_MIN, m.G_MAX, m.C_MIN, m.C_MAX = g_min, g_max, c_min, c_max
    m.use_junction(junction)


def evaluate(cfg, g):
    """Every figure the pages need for one timing plan."""
    g = np.asarray(g, float)
    with model_lock():
        configure(cfg)
        delays = m.approach_delay(g)
        cycle = g.sum() + m.L
        return {"green": g, "cycle": cycle, "average": float(m.control_delay(g)),
                "worst": float(delays.max()), "delays": delays,
                "x": m.FLOW / (m.SAT_FLOW * g / cycle)}


@st.cache_data(show_spinner=False)
def baselines(cfg):
    with model_lock():
        configure(cfg)
        info = {"flow": m.FLOW.copy(), "existing": m.EXISTING_GREEN.copy(),
                "webster": m.webster_baseline(), "lost": m.L,
                "y": float((m.FLOW / m.SAT_FLOW).sum())}
    return info


@st.cache_data(show_spinner="Running ABC...")
def run_abc(cfg, bees, evals, runs):
    if saved_results.is_default(cfg) and (bees, evals) == (20, 4000):
        return saved_results.single(cfg[0], runs)      # same seeds, so the same result
    with model_lock():
        configure(cfg)
        plans, scores, histories, times = [], [], [], []
        for seed in range(runs):
            t = time.perf_counter()
            x, fx, hist = m.abc(m.average_delay, dim=len(m.FLOW), lb=m.G_MIN, ub=m.G_MAX,
                                SN=bees, max_evals=evals, seed=seed)
            times.append(time.perf_counter() - t)
            plans.append(x)
            scores.append(fx)
            histories.append(hist)
    n = min(len(h) for h in histories)
    return (np.array(plans), np.array(scores), np.array([h[:n] for h in histories]),
            np.array(times))


@st.cache_data(show_spinner="Running multi-objective ABC...")
def run_moabc(cfg, evals):
    if saved_results.is_default(cfg) and evals == 12000:
        return saved_results.pareto(cfg[0], run=1)
    with model_lock():
        configure(cfg)
        return mo.moabc(max_evals=evals, seed=0)


# ---------------- Charts ----------------
def bar_by_plan(df, title):
    """Horizontal bars, one per plan, with the value at the tip."""
    order = [p for p in COLORS if p in set(df["Plan"])]
    base = alt.Chart(df).encode(
        y=alt.Y("Plan:N", sort=order, title=None, axis=alt.Axis(labelFontSize=13)),
        x=alt.X("Delay:Q", title=title,
                scale=alt.Scale(domain=[0, float(df["Delay"].max()) * 1.12])),
        tooltip=["Plan", alt.Tooltip("Delay:Q", format=".1f", title="Delay (s/veh)")])
    bars = base.mark_bar(size=22, cornerRadiusEnd=4).encode(
        color=alt.Color("Plan:N", scale=alt.Scale(domain=list(COLORS), range=list(COLORS.values())),
                        legend=None))
    text = base.mark_text(align="left", dx=6, fontSize=13, color=INK).encode(
        text=alt.Text("Delay:Q", format=".1f"))
    return (bars + text).properties(height=170)


def grouped_bars(df, value, title):
    """One group per approach, one bar per plan."""
    order = [p for p in COLORS if p in set(df["Plan"])]
    return alt.Chart(df).mark_bar(cornerRadiusEnd=4).encode(
        x=alt.X("Approach:N", sort=APPROACHES, title=None,
                axis=alt.Axis(labelAngle=0, labelFontSize=12)),
        xOffset=alt.XOffset("Plan:N", sort=order, scale=alt.Scale(paddingInner=0.12)),
        y=alt.Y(f"{value}:Q", title=title),
        color=alt.Color("Plan:N", sort=order, title=None, legend=alt.Legend(orient="top"),
                        scale=alt.Scale(domain=order, range=[COLORS[p] for p in order])),
        tooltip=["Approach", "Plan", alt.Tooltip(f"{value}:Q", format=".1f")],
    ).properties(height=300)


def by_approach(plans, key, value):
    return pd.DataFrame([{"Approach": a, "Plan": name, value: float(v)}
                         for name, r in plans.items() for a, v in zip(APPROACHES, r[key])])


def plan_table(plans):
    return pd.DataFrame([{"Plan": name, **{f"{a} (s)": v for a, v in zip(APPROACHES, r["green"])},
                          "Cycle (s)": r["cycle"], "Average delay (s)": r["average"],
                          "Worst delay (s)": r["worst"],
                          "Max X": r["x"].max()} for name, r in plans.items()])


def show_table(df):
    numbers = df.select_dtypes("number").columns
    st.dataframe(df, hide_index=True, width="stretch", column_config={
        c: st.column_config.NumberColumn(format="%.2f" if c == "Max X" else "%.1f")
        for c in numbers})


def change(new, old):
    return f"{100 * (new / old - 1):+.1f}%"


def main():
    # ---------------- Sidebar ----------------
    with st.sidebar:
        st.header("Settings")
        junction = st.radio("Junction", list(m.JUNCTIONS), horizontal=True)
        with st.expander("Road assumptions", expanded=True):
            lanes = st.number_input("Lanes per approach", 1, 5, {"Junction 1": 2, "Junction 2": 3}[junction],
                                    key=f"lanes_{junction}", help="Not given in the paper: our assumption.")
            sat = st.slider("Saturation flow (veh/h per lane)", 1500, 2100, 1800, 50,
                            help="Not given in the paper: our assumption.")
        with st.expander("Signal limits"):
            g_min, g_max = st.slider("Green time (s)", 5, 90, (8, 45), help="Paper: 8 to 45 s")
            c_min, c_max = st.slider("Cycle length (s)", 40, 240, (60, 180), 5, help="Paper: 60 to 180 s")
        with st.expander("ABC parameters", expanded=True):
            bees = st.slider("Food sources (SN)", 5, 50, 20, 5)
            evals = st.slider("Evaluations per run", 500, 10000, 4000, 500)
            runs = st.slider("Independent runs", 5, 30, 30, 5)

    cfg = (junction, int(lanes), int(sat), g_min, g_max, c_min, c_max)
    base = baselines(cfg)
    n_phase = len(base["flow"])
    if g_min * n_phase + base["lost"] > c_max or g_max * n_phase + base["lost"] < c_min:
        st.error("No timing plan can meet these limits. Widen the green time or cycle length range.")
        st.stop()

    existing, webster = evaluate(cfg, base["existing"]), evaluate(cfg, base["webster"])
    plans, scores, histories, times = run_abc(cfg, bees, evals, runs)
    best = evaluate(cfg, plans[scores.argmin()])

    # ---------------- Page ----------------
    st.title("Traffic signal timing with Artificial Bee Colony")
    st.caption("Two junctions in Dhahran, Saudi Arabia, evening peak. Data: Jamal et al. (2020), "
               "Sustainability 12(5), 1896.")

    tab_problem, tab_abc, tab_mo, tab_try = st.tabs(
        ["Problem and data", "ABC result", "Trade-off", "Try your own timing"])

    with tab_problem:
        st.subheader(f"{junction} today")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Traffic (veh/h)", f"{base['flow'].sum():,.0f}")
        c2.metric("Cycle length (s)", f"{existing['cycle']:.0f}")
        c3.metric("Average delay, our model (s)", f"{existing['average']:.1f}")
        c4.metric("Average delay, paper (s)", f"{m.PAPER_EXISTING_DELAY[junction]:.1f}")
        st.markdown(
            "All four approaches share one cycle, so more green for one approach means a longer wait "
            "for the others. ABC searches for the four green times that give the lowest delay.")
        left, right = st.columns(2)
        with left:
            st.markdown("**Traffic arriving on each approach (veh/h)**")
            flow = pd.DataFrame({"Approach": APPROACHES, "Flow": base["flow"]})
            chart = alt.Chart(flow).encode(
                y=alt.Y("Approach:N", sort=APPROACHES, title=None, axis=alt.Axis(labelFontSize=13)),
                x=alt.X("Flow:Q", title="Vehicles per hour",
                        scale=alt.Scale(domain=[0, float(flow["Flow"].max()) * 1.12])),
                tooltip=["Approach", alt.Tooltip("Flow:Q", format=",.0f")])
            bars = chart.mark_bar(size=22, cornerRadiusEnd=4, color=COLORS["ABC"])
            text = chart.mark_text(align="left", dx=6, fontSize=13, color=INK).encode(
                text=alt.Text("Flow:Q", format=",.0f"))
            st.altair_chart((bars + text).properties(height=210), width="stretch")
        with right:
            st.markdown("**How the problem is set up**")
            st.markdown(
                f"- **Decision variables:** green time of each of the {n_phase} approaches\n"
                "- **Objective 1:** lowest average delay\n"
                "- **Objective 2:** lowest delay on the worst approach\n"
                f"- **Limits:** green {g_min} to {g_max} s, cycle {c_min} to {c_max} s\n"
                f"- **Lost time:** {base['lost']:.0f} s per cycle (yellow and all-red)")
            st.info(f"Lanes ({lanes} per approach) and saturation flow ({sat:,} veh/h per lane) are "
                    "assumptions, because the paper does not give them.")

    with tab_abc:
        st.subheader(f"Lowest average delay at {junction}")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("ABC average delay (s)", f"{best['average']:.1f}")
        c2.metric("Change vs existing", change(best["average"], existing["average"]))
        c3.metric("Change vs Webster", change(best["average"], webster["average"]))
        c4.metric("Time per run (s)", f"{times.mean():.2f}")
        three = {"ABC": best, "Webster": webster, "Existing": existing}
        left, right = st.columns(2)
        with left:
            st.markdown("**Average delay (s/veh)**")
            st.altair_chart(bar_by_plan(pd.DataFrame(
                [{"Plan": k, "Delay": r["average"]} for k, r in three.items()]),
                "Seconds per vehicle"), width="stretch")
        with right:
            st.markdown("**Green time given to each approach (s)**")
            st.altair_chart(grouped_bars(by_approach(three, "green", "Green (s)"), "Green (s)",
                                         "Green time (s)"), width="stretch")
        show_table(plan_table(three))
        st.caption("Worst delay: the approach that waits longest. Max X: traffic divided by capacity on "
                   "the busiest approach; above 1.00 means more traffic than the green time can serve.")

        st.subheader("Convergence")
        conv = pd.DataFrame({"Iteration": np.arange(1, histories.shape[1] + 1),
                             "Median": np.median(histories, axis=0),
                             "Best run": histories.min(axis=0), "Worst run": histories.max(axis=0)})
        x = alt.X("Iteration:Q", title="Iteration", axis=alt.Axis(tickMinStep=1),
                  scale=alt.Scale(domain=[1, int(conv["Iteration"].max())], nice=False))
        band = alt.Chart(conv).mark_area(opacity=0.15, color=COLORS["ABC"]).encode(
            x=x, y=alt.Y("Best run:Q", title="Best delay found so far (s/veh)",
                         scale=alt.Scale(zero=False)), y2="Worst run:Q")
        line = alt.Chart(conv).mark_line(strokeWidth=2, color=COLORS["ABC"]).encode(x=x, y="Median:Q")
        hover = alt.selection_point(fields=["Iteration"], nearest=True, on="pointerover", empty=False)
        dots = alt.Chart(conv).mark_point(size=80, filled=True, color=COLORS["ABC"]).encode(
            x=x, y="Median:Q", opacity=alt.condition(hover, alt.value(1), alt.value(0)),
            tooltip=["Iteration", *[alt.Tooltip(f"{c}:Q", format=".2f")
                                    for c in ("Median", "Best run", "Worst run")]]).add_params(hover)
        st.altair_chart((band + line + dots).properties(height=320), width="stretch")
        median = conv["Median"].to_numpy()
        reached = int(np.argmax(median <= median[-1] * 1.01)) + 1
        st.caption(f"Line: median of {runs} runs. Shaded area: best to worst run. The median run is "
                   f"within 1% of its final delay by iteration {reached}.")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Best run (s)", f"{scores.min():.3f}")
        c2.metric("Mean (s)", f"{scores.mean():.3f}")
        c3.metric("Worst run (s)", f"{scores.max():.3f}")
        c4.metric("Standard deviation (s)", f"{scores.std():.4f}")

    with tab_mo:
        st.subheader("Average delay against the worst approach's delay")
        st.markdown("The lowest average delay can leave one approach waiting much longer. Each blue dot is "
                    "a plan where one goal cannot improve without making the other worse.")
        X, F = run_moabc(cfg, 12000)
        if len(F) > 1:
            pick = st.slider("Choose a plan: lowest average delay on the left, fairest on the right",
                             1, len(F), mo.compromise(F) + 1, key=f"pick_{hash(cfg)}",
                             help="Starts at the compromise plan, closest to the ideal on both goals.")
        else:
            pick = 1
            st.info("With these settings one plan is best on both goals, so there is no trade-off.")
        chosen = evaluate(cfg, X[pick - 1])
        left, right = st.columns([3, 2])
        with left:
            front = pd.DataFrame({"Average": F[:, 0], "Worst": F[:, 1], "Plan": "ABC",
                                  "Greens": [" / ".join(f"{v:.1f}" for v in g) for g in X]})
            refs = pd.DataFrame([{"Average": r["average"], "Worst": r["worst"], "Plan": k,
                                  "Greens": " / ".join(f"{v:.1f}" for v in r["green"])}
                                 for k, r in (("Webster", webster), ("Existing", existing))])
            zoom = st.toggle("Zoom in on the ABC plans", value=False)
            data = front if zoom else pd.concat([front, refs])
            enc = dict(
                x=alt.X("Average:Q", title="Average delay (s/veh)", scale=alt.Scale(zero=False, padding=20)),
                y=alt.Y("Worst:Q", title="Worst approach delay (s/veh)",
                        scale=alt.Scale(zero=False, padding=20)),
                tooltip=["Plan", alt.Tooltip("Average:Q", format=".1f"),
                         alt.Tooltip("Worst:Q", format=".1f"), "Greens"])
            names = ["ABC"] if zoom else list(COLORS)
            points = alt.Chart(data).mark_circle(size=70, opacity=1).encode(
                color=alt.Color("Plan:N", title=None,
                                legend=None if zoom else alt.Legend(orient="top"),
                                scale=alt.Scale(domain=names, range=[COLORS[n] for n in names])), **enc)
            mark = alt.Chart(front.iloc[[pick - 1]]).mark_point(
                size=320, shape="circle", color=INK, strokeWidth=2.5, filled=False).encode(**enc)
            st.altair_chart((points + mark).properties(height=400), width="stretch")
            st.caption("The black ring is the plan you chose.")
        with right:
            c1, c2 = st.columns(2)
            c1.metric("Average delay (s)", f"{chosen['average']:.1f}",
                      f"{change(chosen['average'], existing['average'])} vs existing", delta_color="inverse")
            c2.metric("Worst approach (s)", f"{chosen['worst']:.1f}",
                      f"{change(chosen['worst'], existing['worst'])} vs existing", delta_color="inverse")
            st.markdown("**Chosen plan**")
            show_table(pd.DataFrame({"Approach": APPROACHES, "Green (s)": chosen["green"],
                                     "Delay (s/veh)": chosen["delays"]}))
            st.caption(f"Cycle length {chosen['cycle']:.1f} s")
        table = pd.DataFrame(np.column_stack([X, X.sum(axis=1) + base["lost"], F]), columns=[
            *[f"{a} green (s)" for a in APPROACHES], "Cycle (s)", "Average delay (s/veh)",
            "Worst approach delay (s/veh)"])
        if saved_results.is_default(cfg):
            quality = saved_results.multi_runs(junction)
            c1, c2, c3 = st.columns(3)
            c1.metric("Mean hypervolume, 30 runs", f"{quality['Hypervolume'].mean():.4f}")
            c2.metric("Standard deviation", f"{quality['Hypervolume'].std():.4f}")
            c3.metric("Mean plans per run", f"{quality['Pareto_Plans'].mean():.0f}")
            st.caption("Hypervolume: both delays are divided by the existing timing's values, and the "
                       "reference point is (1, 1). Higher is better.")
        with st.expander(f"All {len(F)} plans"):
            show_table(table)
            st.download_button("Download as CSV", table.round(3).to_csv(index=False),
                               f"pareto_{junction.lower().replace(' ', '_')}.csv", "text/csv")

    with tab_try:
        st.subheader("Can you beat ABC?")
        st.markdown("Set the four green times yourself. The sliders start at the existing timing.")
        cols = st.columns(n_phase)
        mine = [c.slider(f"{a} (s)", 5, 90, int(v), key=f"try_{junction}_{a}")
                for c, a, v in zip(cols, APPROACHES, base["existing"])]
        yours = evaluate(cfg, mine)
        c1, c2, c3 = st.columns(3)
        c1.metric("Your average delay (s)", f"{yours['average']:.1f}")
        c2.metric("ABC average delay (s)", f"{best['average']:.1f}")
        c3.metric("Your cycle length (s)", f"{yours['cycle']:.0f}")
        broken = []
        if min(mine) < g_min or max(mine) > g_max:
            broken.append(f"green times must be {g_min} to {g_max} s")
        if not c_min <= yours["cycle"] <= c_max:
            broken.append(f"the cycle must be {c_min} to {c_max} s")
        if broken:
            st.warning("This plan breaks the limits ABC has to follow: " + " and ".join(broken) + ".")
        elif yours["average"] < best["average"] - 0.05:
            st.success("Your plan beats ABC. Try giving ABC more evaluations in the sidebar.")
        else:
            st.info(f"ABC is {yours['average'] - best['average']:.1f} s per vehicle faster than your plan.")
        show_table(pd.DataFrame({"Approach": APPROACHES, "Your green (s)": yours["green"],
                                 "Your delay (s/veh)": yours["delays"], "ABC green (s)": best["green"],
                                 "ABC delay (s/veh)": best["delays"]}))
