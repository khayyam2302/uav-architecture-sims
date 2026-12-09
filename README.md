# Simulation code and results for autonomous UAV architecture study

Code, raw results, and figure sources for the article:

> M. A. Khan, "Autonomous UAV Architectures for High-Range, Time-Critical, and Precision-Critical Missions: Baseline Selection and Targeted Improvements". Prepared for submission to the *International Journal of Intelligent Robotics and Applications* (Springer).

Table and figure numbers below refer to the manuscript and may change during review.

## How to cite

The article has not been published yet. Until it is, please cite it as:

```
Khan, M.A.: Autonomous UAV architectures for high-range, time-critical, and
precision-critical missions: baseline selection and targeted improvements.
Manuscript prepared for International Journal of Intelligent Robotics
and Applications (2026). Code: https://github.com/khayyam2302/uav-architecture-sims
```

The volume, pages, and DOI will be added here after publication.

## Contents

- `code/`: simulation and analysis scripts. `python3 code/run_all.py` reruns every study and rebuilds every figure. It took about 4.5 minutes on a 4-core machine. Seeds are fixed, so the JSON results come out the same on every run. Python packages are listed in `code/requirements.txt`. `make_figures_pptx.py` also needs LibreOffice (`soffice`), `pdfcrop` (TeX Live) and `pdftoppm` (poppler).
- `results/*.json`: the raw numbers quoted in the article. The four simulation studies (E1 speed cap, E1 MPC budget, E2, E3) include 95% confidence intervals. The energy budget and the runtime assurance timeout study are deterministic. The decision analysis reports rank-1 shares from 20,000 random perturbation trials, without intervals.
- `figures/plots/`: plots in PDF and PNG.
- `figures/diagrams/`: diagrams exported from slides 1 to 5 of the deck, in PDF and PNG.
- `figures/pptx/UAV_article_figures.pptx`: all figures as editable PowerPoint slides, with a PDF copy. Slides 1 to 5 are drawn with native shapes. Slides 6 to 10 hold the plots as images. After editing the slides, rerun `python3 code/make_figures_pptx.py` to export the diagrams again.

## Scripts

| Script | Output | Article |
| --- | --- | --- |
| `sim_e1_speedcap.py` | E1 speed-cap Monte Carlo with Clopper-Pearson intervals | Table 12, Fig. 6 |
| `sim_e1_mpc_budget.py` | E1 bounded-time MPC study with bootstrap intervals | Fig. 7 |
| `sim_e2_terminal.py` | E2 terminal descent with disturbance observer, integral action and phase gate | Table 13, Fig. 8 |
| `sim_e3_fusion.py` | E3 health-weighted fusion: eigenvector projection, 1-DOF gate, readmission with probation, lock-out recovery | Table 14, Fig. 9 |
| `sim_rta.py` | Safe speed against staleness timeout when the companion computer freezes | Table 15 |
| `energy_budget.py` | Energy and power budget for the 10 kg quadplane | Table 5, Fig. 1 |
| `mcdm.py` | Weighted decision matrix and sensitivity analysis (reads `results/energy_budget.json`, so run `energy_budget.py` first) | Tables 7 and 8 |
| `make_figures_pptx.py` | PowerPoint deck and diagram exports | Figs. 2, 3, 4, 5, 10 |
| `common.py` | Shared helpers: plot style, file output, Gauss-Markov noise, bootstrap and Clopper-Pearson intervals | |

## Diagram files and article figures

| File | Article |
| --- | --- |
| `fig1_architecture` | Fig. 2 |
| `fig4_latency_budget` | Fig. 3 |
| `fig2_phases` | Fig. 4 |
| `fig3_nav_modes` | Fig. 5 |
| `fig5_validation` | Fig. 10 |

| File | Article |
| --- | --- |
| `fig_energy_radius` | Fig. 1 |
| `fig_e1_speedcap` | Fig. 6 |
| `fig_e1_mpc_budget` | Fig. 7 |
| `fig_e2_terminal` | Fig. 8 |
| `fig_e3_fusion` | Fig. 9 |

## Evidence level

All results come from low-order models with stated assumptions (Table 11). The solver times in the MPC study are synthetic by design. The E1 latency distribution (median 50 ms, p99 143 ms, p99.9 202 ms) is a stress case, heavier than the 50 ms p99 design budget. None of the results comes from flight.
