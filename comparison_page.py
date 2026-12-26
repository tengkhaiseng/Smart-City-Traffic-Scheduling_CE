"""Comparison page: the four algorithms side by side, from the files in comparison/."""
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from ga_app import ga_traffic as model

FOLDER = Path(__file__).with_name("comparison")
COLORS = {"ABC": "#257de0", "GA": "#f47230", "ES": "#00b894", "PSO": "#6a4ce2"}
DASHES = {"ABC": "solid", "GA": "dash", "ES": "dot", "PSO": "dashdot"}
GREY = "#94a3b8"
TIE = 0.01      # delays closer than 0.01 s are treated as equal


@st.cache_data(show_spinner=False)
def read(name, modified):
    return pd.read_csv(FOLDER / f"{name}.csv")


def load(name, junction):
    df = read(name, (FOLDER / f"{name}.csv").stat().st_mtime)
    return df[df["Junction"] == junction]


def show(fig, key, height):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig, width="stretch", key=key)


def names(items):
    items = list(items)
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def main():
    junction = st.sidebar.radio("Junction", [1, 2], format_func=lambda j: f"Junction {j}",
                                key="comparison_junction")
    single, multi = load("single_runs", junction), load("multi_runs", junction)
    curves, plans = load("single_convergence", junction), load("pareto_plans", junction)
    existing = model.existing_objectives(junction)
    s, m = single.groupby("Algorithm"), multi.groupby("Algorithm")
    order = list(COLORS)

    st.title("Comparison of ABC, GA, ES and PSO")
    st.caption(f"Junction {junction}. 30 runs per algorithm, with the same delay formula, limits and "
               "number of evaluations.")

    # ---------------- Single-objective ----------------
    st.header("Single-objective: lowest average delay")
    table = pd.DataFrame({
        "Best (s)": s["Best_Delay"].min(), "Mean (s)": s["Best_Delay"].mean(),
        "Worst (s)": s["Best_Delay"].max(), "Std. dev. (s)": s["Best_Delay"].std(),
        "Mean reduction (%)": s["Reduction_pct"].mean(),
        "Mean accuracy gap (%)": s["Accuracy_Gap_pct"].mean(),
        "Evaluations to converge": s["Convergence_Evaluations"].mean(),
        "Time per run (s)": s["Time_s"].mean()}).loc[order]
    mean = table["Mean (s)"]
    best = [a for a in order if mean[a] <= mean.min() + TIE]
    fastest = table["Evaluations to converge"].idxmin()
    lead = f"have the lowest mean delay, within {TIE} s of each other" if len(best) > 1 \
        else "has the lowest mean delay"
    st.markdown(
        f"- All four cut the average delay from **{existing[0]:.1f} s** to about "
        f"**{mean.min():.1f} s** ({table['Mean reduction (%)'].min():.1f}% to "
        f"{table['Mean reduction (%)'].max():.1f}% less).\n"
        f"- {names(best)} {lead}.\n"
        f"- {fastest} converges with the fewest evaluations "
        f"(about {table.loc[fastest, 'Evaluations to converge']:.0f}).")

    left, right = st.columns(2)
    with left:
        labels = ["Existing", *order]
        values = [existing[0], *mean]
        fig = go.Figure(go.Bar(x=values, y=labels, orientation="h", width=0.6,
                               marker_color=[GREY, *COLORS.values()],
                               text=[f"{v:.2f}" for v in values], textposition="outside",
                               hovertemplate="%{y}: %{x:.3f} s/veh<extra></extra>"))
        fig.update_layout(title="Mean average delay (s/veh)", showlegend=False)
        fig.update_yaxes(autorange="reversed")
        fig.update_xaxes(range=[0, existing[0] * 1.15])
        show(fig, "bars", 380)
    with right:
        fig = go.Figure()
        for a in order:
            c = curves[curves["Algorithm"] == a]
            fig.add_scatter(x=c["Evaluations"], y=c["Best_Delay"], name=a, mode="lines",
                            line=dict(color=COLORS[a], dash=DASHES[a], width=2),
                            hovertemplate="%{y:.2f} s")
        fig.update_layout(title="Convergence: mean of 30 runs", hovermode="x unified",
                          legend=dict(orientation="h", y=-0.25))
        fig.update_xaxes(title="Evaluations used", range=[0, 1500])
        fig.update_yaxes(title="Best delay so far (s/veh)")
        show(fig, "curves", 380)
    st.dataframe(table.reset_index(), hide_index=True, width="stretch", column_config={
        **{c: st.column_config.NumberColumn(format="%.3f") for c in
           ("Best (s)", "Mean (s)", "Worst (s)", "Mean accuracy gap (%)", "Time per run (s)")},
        "Std. dev. (s)": st.column_config.NumberColumn(format="%.5f"),
        "Mean reduction (%)": st.column_config.NumberColumn(format="%.2f"),
        "Evaluations to converge": st.column_config.NumberColumn(format="%.0f")})
    st.caption(
        f"Accuracy gap: compared with the group reference, {model.REFERENCE_DELAY[junction]:.5f} s. "
        "Converge: the best delay is within 1% of that run's final delay. The chart shows the first "
        "1,500 of about 4,000 evaluations; double-click it to see all. GA uses whole-second green "
        "times, so it cannot reach the reference exactly.")

    # ---------------- Multi-objective ----------------
    st.header("Multi-objective: average delay and worst approach")
    table2 = pd.DataFrame({
        "Mean hypervolume": m["Hypervolume"].mean(), "Std. dev. hypervolume": m["Hypervolume"].std(),
        "Lowest hypervolume": m["Hypervolume"].min(), "Mean plans per run": m["Pareto_Plans"].mean(),
        "Mean lowest average delay (s)": m["Lowest_Average_Delay"].mean(),
        "Mean lowest worst delay (s)": m["Lowest_Worst_Delay"].mean(),
        "Time per run (s)": m["Time_s"].mean()}).loc[order]
    top = table2["Mean hypervolume"].idxmax()
    spread = 100 * (1 - table2["Mean hypervolume"].min() / table2["Mean hypervolume"].max())
    st.markdown(f"- {top} has the highest mean hypervolume "
                f"(**{table2.loc[top, 'Mean hypervolume']:.4f}**), but the four are within "
                f"{spread:.1f}% of each other.\n"
                "- GA has fewer plans because only a few whole-second plans are on the best front.")

    fig = make_subplots(rows=1, cols=4, subplot_titles=order, shared_xaxes="all", shared_yaxes="all",
                        horizontal_spacing=0.02)
    fronts = {}
    for a in order:                             # the run with the median hypervolume, not the best
        runs = multi[multi["Algorithm"] == a].sort_values("Hypervolume")
        run = runs.iloc[len(runs) // 2]["Run"]
        fronts[a] = plans[(plans["Algorithm"] == a) & (plans["Run"] == run)]
    for k, a in enumerate(order, 1):
        others = pd.concat([f for b, f in fronts.items() if b != a])
        fig.add_scatter(x=others["Average_Delay"], y=others["Worst_Delay"], mode="markers", row=1, col=k,
                        marker=dict(color="#d5dbe3", size=6), hoverinfo="skip")
        f = fronts[a]
        fig.add_scatter(x=f["Average_Delay"], y=f["Worst_Delay"], mode="markers", row=1, col=k, name=a,
                        marker=dict(color=COLORS[a], size=8), customdata=f[model.APPROACHES],
                        hovertemplate="Average %{x:.2f} s<br>Worst %{y:.2f} s<br>Greens %{customdata[0]:.1f}"
                                      " / %{customdata[1]:.1f} / %{customdata[2]:.1f} / %{customdata[3]:.1f}")
        fig.update_xaxes(title="Average delay (s)", row=1, col=k)
    fig.update_yaxes(title="Worst approach delay (s)", row=1, col=1)
    fig.update_layout(showlegend=False)
    show(fig, "fronts", 380)
    st.caption("Each panel shows one algorithm in colour and the other three in grey. Lower left is "
               "better. The run with the median hypervolume is shown for each algorithm.")
    st.dataframe(table2.reset_index(), hide_index=True, width="stretch", column_config={
        **{c: st.column_config.NumberColumn(format="%.4f") for c in table2.columns[:3]},
        "Mean plans per run": st.column_config.NumberColumn(format="%.1f"),
        **{c: st.column_config.NumberColumn(format="%.2f") for c in table2.columns[4:]}})
    st.caption("Hypervolume: both delays are divided by the existing timing's values, and the reference "
               "point is (1, 1). Higher is better.")

    st.info("Run times were measured on one computer. They also depend on how each member wrote the "
            "code, so compare the number of evaluations first.")
    left, right = st.columns(2)
    left.download_button("Download single-objective table (CSV)", table.to_csv(),
                         f"comparison_single_junction_{junction}.csv", "text/csv")
    right.download_button("Download multi-objective table (CSV)", table2.to_csv(),
                          f"comparison_multi_junction_{junction}.csv", "text/csv")
