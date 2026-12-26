import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from ga_app import ga_traffic as ga

# ============================================================
# SMART CITY TRAFFIC LIGHT OPTIMIZATION
# Single-objective GA + multi-objective NSGA-II (custom)
# ============================================================

GA_COLOR, EXISTING_COLOR, OTHER_COLOR = "#257de0", "#00b894", "#94a3b8"


@st.cache_data(show_spinner=False)
def load_result(name, modified):
    """`modified` is the file time, so new results are picked up automatically."""
    return pd.read_csv(ga.DATA_DIR / f"{name}.csv")


def saved(name, junction):
    path = ga.DATA_DIR / f"{name}.csv"
    if not path.is_file():
        st.error("Saved results not found. Run `python -m ga_app.generate_results` first, or use a live run.")
        st.stop()
    df = load_result(name, path.stat().st_mtime)
    return df[df["Junction"] == junction].reset_index(drop=True)


def show(fig, key, height=380):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=50, b=10), legend_title_text="")
    st.plotly_chart(fig, width="stretch", key=key)


# ------------------------- Shared parts -------------------------
def compare_plan(plan, junction, key):
    """Green time and delay of each approach, existing timing against one GA plan."""
    volume, _, existing = ga.junction_data(junction)
    rows = []
    for name, greens in (("Existing", existing), ("GA", plan)):
        _, X, d1, d2 = ga.approach_details(greens, junction)
        for k, approach in enumerate(ga.APPROACHES):
            rows.append({"Timing": name, "Approach": approach, "Volume (veh/h)": volume[k],
                         "Green time (s)": greens[k], "Degree of saturation X": X[k],
                         "d1 (s)": d1[k], "d2 (s)": d2[k], "Delay (s/veh)": d1[k] + d2[k]})
    table = pd.DataFrame(rows)
    colors = {"Existing": EXISTING_COLOR, "GA": GA_COLOR}
    left, right = st.columns(2)
    for column, y, title in ((left, "Green time (s)", "Green time by approach"),
                             (right, "Delay (s/veh)", "Delay by approach")):
        with column:
            fig = px.bar(table, x="Approach", y=y, color="Timing", barmode="group", title=title,
                         color_discrete_map=colors, text_auto=".0f")
            fig.update_traces(textposition="outside", textangle=0, cliponaxis=False)
            fig.update_layout(legend=dict(orientation="h", y=-0.2))
            show(fig, f"{key}_{y}")
    with st.expander("Table: delay of each approach (d = d1 + d2)"):
        st.dataframe(table.round(2), hide_index=True, width="stretch")


def live_settings(key, generations, junction):
    """Live-run form. Returns the submitted settings, or None."""
    with st.form(f"{key}_form_{junction}"):
        c1, c2, c3 = st.columns(3)
        pop = c1.number_input("Population size", 10, 200, ga.POP_SIZE, 10)
        gens = c2.number_input("Generations", 10, 1000, generations, 10)
        runs = c3.number_input("Independent runs", 1, 30, 1, 1)
        c4, c5, c6 = st.columns(3)
        pc = c4.slider("Crossover probability", 0.0, 1.0, ga.CROSSOVER_PROB, 0.05)
        pm = c5.slider("Mutation probability", 0.0, 1.0, ga.MUTATION_PROB, 0.01)
        seed = c6.number_input("First random seed", 0, 999999, 42, 1)
        if st.form_submit_button("▶ Run optimization", type="primary", width="stretch"):
            return dict(pop_size=int(pop), generations=int(gens), crossover_prob=pc,
                        mutation_prob=pm), range(int(seed), int(seed) + int(runs))
    return None


def results_for(kind, junction, algorithm, tables, names, generations):
    """Return the result tables, from the saved files or from a live run."""
    source = st.radio("Results", ["Saved results (30 runs)", "Live run"], horizontal=True,
                      key=f"{kind}_source")
    if source.startswith("Saved"):
        return "saved", [saved(name, junction) for name in names]

    state = f"{kind}_live_{junction}"
    submitted = live_settings(kind, generations, junction)
    if submitted:
        settings, seeds = submitted
        bar, results = st.progress(0.0, "Running..."), []
        for n, seed in enumerate(seeds, 1):
            results.append(algorithm(junction, seed=seed, **settings))
            bar.progress(n / len(seeds), f"Run {n} of {len(seeds)} finished")
        bar.empty()
        st.session_state[state] = tables(junction, seeds, results)
    if state not in st.session_state:
        st.info("Choose the settings and press **Run optimization**.")
        return "live", None
    return "live", st.session_state[state]


# ------------------------- Pages -------------------------
def overview_page(junction):
    volume, sat_flow, existing = ga.junction_data(junction)
    average, worst = ga.existing_objectives(junction)
    st.subheader("Problem and data")
    c = st.columns(4)
    c[0].metric("Existing average delay", f"{average:.2f} s/veh")
    c[1].metric("Existing worst approach delay", f"{worst:.2f} s/veh")
    c[2].metric("Existing cycle", f"{ga.cycle_length(existing):.0f} s")
    c[3].metric("Total traffic", f"{volume.sum():,.0f} veh/h")

    left, right = st.columns(2)
    with left:
        fig = px.bar(x=ga.APPROACHES, y=volume, text_auto=",.0f", title="Traffic volume by approach",
                     labels={"x": "Approach", "y": "Volume (veh/h)"},
                     color_discrete_sequence=[OTHER_COLOR])
        show(fig, "volume")
    with right:
        st.markdown("**Settings (the same for every algorithm in the group)**")
        st.dataframe(pd.DataFrame([
            ("Decision variables", "4 green times (NB, SB, WB, EB)"),
            ("Green time", f"{ga.MIN_GREEN} to {ga.MAX_GREEN} s"),
            ("Cycle length", f"{ga.MIN_CYCLE} to {ga.MAX_CYCLE} s (greens + {ga.LOST_TIME} s lost time)"),
            ("Lanes per approach", f"{ga.LANES[junction]} (assumption)"),
            ("Saturation flow per approach", f"{sat_flow:,.0f} veh/h (assumption)"),
            ("Objective 1", "Lowest average delay (weighted)"),
            ("Objective 2", "Lowest worst approach delay"),
        ], columns=["Setting", "Value"]), hide_index=True, width="stretch")

    with st.expander("Dataset and delay formula", expanded=False):
        rows = ga.TRAFFIC[ga.TRAFFIC["intersection"] == junction]
        st.dataframe(rows, hide_index=True, width="stretch")
        st.caption("Source: Jamal et al. (2020), Sustainability 12(5), 1896, Table 1. "
                   "Blank volumes in the original table are treated as 0.")
        st.latex(r"d = d_1 + d_2")
        st.latex(r"d_1 = \frac{0.5\,C\,(1-g/C)^2}{1-\min(1,X)\,g/C}")
        st.latex(r"d_2 = 900T\left[(X-1)+\sqrt{(X-1)^2+\frac{8kIX}{cT}}\right]")
        st.caption("HCM 2000 control delay with T = 0.25 h, k = 0.5, I = 1. "
                   "The delays are model estimates, not field measurements.")
    st.info("The existing timing is the original one from the dataset. It is not adjusted, "
            "even where it exceeds the optimisation limits.")


def single_page(junction):
    st.subheader("Single-objective GA")
    st.caption("Minimises the average delay. Tournament selection, one-point crossover, "
               "random-reset mutation and elitism.")
    source, tables = results_for("single", junction, ga.run_single_ga, ga.single_tables,
                                 ["ga_single_runs", "ga_single_convergence"], ga.SINGLE_GENERATIONS)
    if tables is None:
        return
    runs, history = tables
    best = runs.loc[runs["Best_Delay"].idxmin()]
    existing = ga.existing_objectives(junction)[0]

    c = st.columns(4)
    c[0].metric("Best average delay", f"{best['Best_Delay']:.2f} s/veh")
    c[1].metric("Existing average delay", f"{existing:.2f} s/veh")
    c[2].metric("Reduction", f"{best['Reduction_pct']:.1f}%")
    c[3].metric("Cycle", f"{best['Cycle_s']:.0f} s")
    c = st.columns(4)
    c[0].metric("Mean of all runs", f"{runs['Best_Delay'].mean():.2f} s/veh")
    c[1].metric("Mean accuracy gap", f"{runs['Accuracy_Gap_pct'].mean():.3f}%")
    c[2].metric("Mean convergence generation", f"{runs['Convergence_Generation'].mean():.1f}")
    c[3].metric("Evaluations per run", f"{int(best['Evaluations']):,}")

    compare_plan(best[ga.APPROACHES].to_numpy(float), junction, f"single_{source}")

    run = st.selectbox("Convergence curve: select run", runs["Run"], key=f"single_run_{source}")
    curve = history[history["Run"] == run]
    fig = go.Figure()
    fig.add_scatter(x=curve["Generation"], y=curve["Mean_Delay"], name="Population mean",
                    line=dict(color=OTHER_COLOR, width=2))
    fig.add_scatter(x=curve["Generation"], y=curve["Best_Delay"], name="Best so far",
                    line=dict(color=GA_COLOR, width=2))
    fig.update_layout(title=f"GA convergence, run {run}", xaxis_title="Generation",
                      yaxis_title="Average delay (s/veh)", hovermode="x unified")
    show(fig, "single_convergence")

    st.markdown("**Statistics across runs**")
    stats = runs["Best_Delay"].agg(["min", "mean", "median", "max", "std"])
    stats.index = ["Best", "Mean", "Median", "Worst", "Standard deviation"]
    st.dataframe(stats.rename("Average delay (s/veh)").to_frame().round(4), width="stretch")
    with st.expander("All runs"):
        st.dataframe(runs.round(4), hide_index=True, width="stretch")
    st.caption(f"Accuracy gap: compared with the group reference, {ga.REFERENCE_DELAY[junction]:.5f} s. "
               "Convergence: first generation within 1% of the final best. The GA uses whole-second "
               "green times, so it cannot reach the reference exactly.")
    st.download_button("Download run results (CSV)", runs.to_csv(index=False),
                       f"ga_single_runs_junction_{junction}.csv", "text/csv")


def multi_page(junction):
    st.subheader("Multi-objective NSGA-II")
    st.caption("Minimises the average delay and the worst approach delay together. "
               "Non-dominated sorting, crowding distance and elitist selection.")
    source, tables = results_for(
        "multi", junction, ga.run_nsga2, ga.multi_tables,
        ["ga_multi_runs", "ga_multi_convergence", "ga_pareto_plans"], ga.MULTI_GENERATIONS)
    if tables is None:
        return
    runs, history, plans = tables

    c = st.columns(4)
    c[0].metric("Mean hypervolume", f"{runs['Hypervolume'].mean():.4f}")
    c[1].metric("Mean Pareto plans per run", f"{runs['Pareto_Plans'].mean():.1f}")
    c[2].metric("Lowest average delay", f"{runs['Lowest_Average_Delay'].min():.2f} s/veh")
    c[3].metric("Lowest worst approach delay", f"{runs['Lowest_Worst_Delay'].min():.2f} s/veh")

    run = st.selectbox("Select run", runs["Run"], key=f"multi_run_{source}")
    front = plans[plans["Run"] == run].sort_values("Average_Delay").reset_index(drop=True)
    balanced = ga.balanced_index(front[["Average_Delay", "Worst_Delay"]])
    number = 1
    if len(front) > 1:
        number = st.slider("Choose a plan (1 = lowest average delay)", 1, len(front), balanced + 1,
                           key=f"plan_{source}_{junction}_{run}_{len(front)}")
    chosen = front.iloc[number - 1]

    hover = ga.APPROACHES + ["Cycle_s"]
    fig = px.scatter(front, x="Average_Delay", y="Worst_Delay", hover_data=hover,
                     color_discrete_sequence=[GA_COLOR], title=f"Pareto front, run {run}",
                     labels={"Average_Delay": "Average delay (s/veh)",
                             "Worst_Delay": "Worst approach delay (s/veh)"})
    fig.update_traces(marker_size=9, name="Pareto plans", showlegend=True)
    fig.add_scatter(x=[chosen["Average_Delay"]], y=[chosen["Worst_Delay"]], mode="markers",
                    name="Chosen plan", marker=dict(size=17, symbol="star", color="#f47230"))
    show(fig, "pareto", 430)
    st.caption(f"Plan {balanced + 1} is the balanced plan: closest to the best value of both objectives.")

    existing = ga.existing_objectives(junction)
    c = st.columns(3)
    for column, label, value, old in ((c[0], "Average delay", chosen["Average_Delay"], existing[0]),
                                      (c[1], "Worst approach delay", chosen["Worst_Delay"], existing[1])):
        column.metric(label, f"{value:.2f} s/veh",
                      f"{-ga.percent_reduction(old, value):.1f}% against existing", delta_color="inverse")
    c[2].metric("Cycle", f"{chosen['Cycle_s']:.0f} s")
    compare_plan(chosen[ga.APPROACHES].to_numpy(float), junction, f"multi_{source}")

    curve = history[history["Run"] == run].rename(columns={
        "Best_Average_Delay": "Lowest average delay", "Best_Worst_Delay": "Lowest worst approach delay"})
    fig = px.line(curve, x="Generation", y=["Lowest average delay", "Lowest worst approach delay"],
                  color_discrete_sequence=[GA_COLOR, "#f47230"], title=f"NSGA-II convergence, run {run}",
                  labels={"value": "Delay (s/veh)"})
    show(fig, "multi_convergence")
    with st.expander("All runs"):
        st.dataframe(runs.round(4), hide_index=True, width="stretch")
    st.caption("Hypervolume: both objectives are divided by the existing-timing values, and the "
               "reference point is (1, 1). Higher is better.")
    left, right = st.columns(2)
    left.download_button("Download run results (CSV)", runs.to_csv(index=False),
                         f"ga_multi_runs_junction_{junction}.csv", "text/csv")
    right.download_button("Download Pareto plans (CSV)", plans.to_csv(index=False),
                          f"ga_pareto_plans_junction_{junction}.csv", "text/csv")


PAGES = {"Problem and data": overview_page, "Single-objective GA": single_page,
         "Multi-objective NSGA-II": multi_page}


def main():
    with st.sidebar:
        st.header("🚦 Traffic GA")
        page = st.radio("Page", list(PAGES))
        junction = st.selectbox("Junction", [1, 2], format_func=lambda j: f"Junction {j}")
        st.caption("Dhahran, Saudi Arabia. Each junction is optimised separately.")
    st.title("🚦 Smart City Traffic Light Optimization Using GA")
    st.caption(f"Junction {junction} • 4 approaches • Single-objective GA and multi-objective NSGA-II")
    PAGES[page](junction)


if __name__ == "__main__":
    main()
