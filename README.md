# Smart City Traffic Light Scheduling

One dashboard for four evolutionary algorithms that set the green times of two junctions in Dhahran,
Saudi Arabia (JIE42903 Evolutionary Computing group project).

| Page | Folder |
|---|---|
| Home | `home_page.py` |
| ABC - Artificial Bee Colony | `abc_app/` |
| GA - Genetic Algorithm | `ga_app/` |
| ES - Evolution Strategy | `es_app/` |
| PSO - Particle Swarm Optimization | `pso_app/` |
| Comparison of all four | `comparison_page.py`, `comparison/` |

## Run it

```
pip install -r requirements.txt
python -m streamlit run app.py
```

`python generate_comparison.py` runs all four algorithms again (30 runs each) and updates the
Comparison page. It takes a few minutes.

## Shared settings

- Four green times per junction, 8 to 45 s each; cycle 60 to 180 s; lost time 20 s per cycle
- Delay: HCM 2000, d = d1 + d2
- Objectives: volume-weighted average delay, and worst approach delay
- About 4,000 evaluations per single-objective run and 12,000 per multi-objective run
- Assumptions, not in the paper: 2 lanes per approach at Junction 1 and 3 at Junction 2,
  1,800 veh/h per lane

## Data

Jamal, A., Rahman, M. T., Al-Ahmadi, H. M., Ullah, I., & Zahid, M. (2020). Intelligent intersection
control for delay optimization: Using meta-heuristic search algorithms. *Sustainability, 12*(5), 1896.
https://doi.org/10.3390/su12051896
