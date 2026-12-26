"""Home page: the problem, the shared settings and the data."""
import pandas as pd
import streamlit as st

from ga_app import ga_traffic as model


def main():
    st.title("🚦 Smart City Traffic Light Scheduling")
    st.markdown("Finding better green times for two busy junctions in Dhahran, Saudi Arabia, "
                "with four evolutionary algorithms.")

    st.subheader("The problem")
    st.markdown(
        "Both junctions use long fixed signal cycles, so drivers wait a long time. The four approaches "
        "share one cycle: more green for one approach means a longer wait for the others. Each "
        "algorithm searches for the four green times that reduce this waiting.")
    columns = st.columns(4)
    for j in (1, 2):
        average, worst = model.existing_objectives(j)
        columns[2 * j - 2].metric(f"Junction {j}: average delay today", f"{average:.1f} s/veh")
        columns[2 * j - 1].metric(f"Junction {j}: worst approach today", f"{worst:.1f} s/veh")

    left, right = st.columns(2)
    with left:
        st.subheader("Objectives")
        st.markdown("1. Lowest **average delay** per vehicle, weighted by traffic volume\n"
                    "2. Lowest delay on the **worst approach**, so no road waits too long\n\n"
                    "The single-objective version uses only the first one. "
                    "The multi-objective version uses both.")
        st.subheader("The four algorithms")
        st.markdown(
            "- **ABC:** employed, onlooker and scout bees search around good timing plans\n"
            "- **GA:** selection, crossover and mutation of timing plans\n"
            "- **ES:** self-adaptive mutation, then the best plans survive\n"
            "- **PSO:** particles move towards their own best and the group's best plan")
        st.info("Use **Choose a dashboard** in the sidebar to open an algorithm or the comparison.")
    with right:
        st.subheader("Settings shared by all four")
        st.table(pd.DataFrame([
            ("Decision variables", "4 green times per junction (NB, SB, WB, EB)"),
            ("Green time", f"{model.MIN_GREEN} to {model.MAX_GREEN} s"),
            ("Cycle length", f"{model.MIN_CYCLE} to {model.MAX_CYCLE} s"),
            ("Lost time", f"{model.LOST_TIME} s per cycle"),
            ("Lanes per approach*", "2 at Junction 1, 3 at Junction 2"),
            ("Saturation flow*", f"{model.SAT_FLOW_PER_LANE:,.0f} veh/h per lane"),
            ("Delay formula", "HCM 2000, d = d1 + d2"),
            ("Single-objective", "About 4,000 evaluations per run, 30 runs"),
            ("Multi-objective", "About 12,000 evaluations per run, 30 runs"),
        ], columns=["Setting", "Value"]).set_index("Setting"))
        st.caption("*Assumptions, because the source paper does not give them.")

    with st.expander("Dataset"):
        st.dataframe(model.TRAFFIC, hide_index=True, width="stretch")
        st.caption("Blank volumes in the original table are treated as 0.")
    st.caption(
        "Data: Jamal, A., Rahman, M. T., Al-Ahmadi, H. M., Ullah, I., & Zahid, M. (2020). Intelligent "
        "intersection control for delay optimization: Using meta-heuristic search algorithms. "
        "Sustainability, 12(5), 1896. https://doi.org/10.3390/su12051896. "
        "All delays shown here are model estimates, not field measurements.")
