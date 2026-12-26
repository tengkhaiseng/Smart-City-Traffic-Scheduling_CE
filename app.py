"""Group dashboard: traffic signal timing with ABC, GA, ES and PSO.

Run it from this folder with:  python -m streamlit run app.py
"""
import streamlit as st

import comparison_page
import home_page
from abc_app import dashboard as abc_dashboard
from es_app import dashboard as es_dashboard
from ga_app import dashboard as ga_dashboard
from pso_app import dashboard as pso_dashboard

PAGES = {
    "Home": home_page.main,
    "ABC - Artificial Bee Colony": abc_dashboard.main,
    "GA - Genetic Algorithm": ga_dashboard.main,
    "ES - Evolution Strategy": es_dashboard.main,
    "PSO - Particle Swarm": pso_dashboard.main,
    "Comparison of all four": comparison_page.main,
}

st.set_page_config(page_title="Traffic signal optimisation", page_icon="🚦", layout="wide")

with st.sidebar:
    page = st.selectbox("Choose a dashboard", list(PAGES), key="dashboard")
    st.divider()

PAGES[page]()
