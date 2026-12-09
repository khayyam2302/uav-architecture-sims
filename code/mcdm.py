"""Weighted multi-criteria decision analysis for baseline selection, with sensitivity analysis.

Scores follow the anchored rubric in the paper (Table V). C1 is computed from the
analytic energy model (energy_budget.py) as 1 + 4*min(R_max, 50)/50. Other scores
are rubric judgments. Sensitivity: random weights (Dirichlet), score noise, and
alternative mission profiles. Analysis only; no simulation.
"""
import json, os
import numpy as np
from common import dump, RES

er = json.load(open(os.path.join(RES, "energy_budget.json")))["airframe_max_radius_km"]
c1 = lambda R: 1 + 4 * min(R, 50) / 50
R_FW = 60.0  # fixed-wing without hover phases exceeds 50 km in the same model; capped at 50 for scoring
CAND = {
 "A Multirotor, autopilot only":          [c1(er["Multirotor"]), 2, 3, 1, 5],
 "B Multirotor, dual-tier agile":         [c1(er["Multirotor"]), 5, 5, 4, 3],
 "C Fixed-wing, autopilot only":          [c1(R_FW),             2, 1, 1, 5],
 "D Quadplane, autopilot only":           [c1(er["Quadplane"]),  2, 3, 1, 5],
 "E Quadplane, dual-tier + RTA":          [c1(er["Quadplane"]),  4, 4, 4, 4],
 "F Tailsitter, dual-tier + RTA":         [c1(er["Tailsitter"]), 4, 3, 4, 3],
 "G End-to-end learned (multirotor)":     [c1(er["Multirotor"]), 5, 4, 2, 1],
 "H Tiltrotor, dual-tier + RTA":          [c1(er["Tiltrotor"]),  4, 4, 4, 3],
}
names = list(CAND); S = np.array([CAND[n] for n in names])
W0 = np.array([0.25, 0.20, 0.25, 0.15, 0.15])
PROFILES = {"Baseline mission (this paper)": W0,
            "Long-range survey": np.array([0.40, 0.15, 0.10, 0.20, 0.15]),
            "Short-range precision": np.array([0.05, 0.25, 0.35, 0.15, 0.20]),
            "Safety-dominated (certification)": np.array([0.20, 0.10, 0.20, 0.15, 0.35]),
            "Equal weights": np.full(5, 0.2)}

def wsm(w, s=S): return s @ w
rng = np.random.default_rng(7)
out = {"scores": {n: [round(float(v), 2) for v in CAND[n]] for n in names}, "weights_base": W0.tolist(), "profiles": {}}
for pn, w in PROFILES.items():
    v = wsm(w); order = np.argsort(-v)
    out["profiles"][pn] = {"weights": w.tolist(), "ranking": [(names[i], round(float(v[i]), 3)) for i in order]}
    print(pn, [(names[i][:1], round(float(v[i]), 2)) for i in order[:4]])
# maximin (worst criterion) as a second aggregation rule
out["maximin"] = {n: float(min(CAND[n])) for n in names}
def rank1_freq(sampler, n=20000):
    wins = np.zeros(len(names))
    for _ in range(n):
        w, s = sampler()
        wins[np.argmax(wsm(w, s))] += 1
    return {names[i]: float(wins[i] / n) for i in range(len(names))}
out["rank1_weights_near_base"] = rank1_freq(lambda: (rng.dirichlet(20 * W0), S))
out["rank1_weights_uniform"] = rank1_freq(lambda: (rng.dirichlet(np.ones(5)), S))
out["rank1_scores_noise"] = rank1_freq(lambda: (W0, np.clip(S + rng.uniform(-0.75, 0.75, S.shape), 1, 5)))
out["rank1_both"] = rank1_freq(lambda: (rng.dirichlet(20 * W0), np.clip(S + rng.uniform(-0.75, 0.75, S.shape), 1, 5)))
for k in ["rank1_weights_near_base", "rank1_weights_uniform", "rank1_scores_noise", "rank1_both"]:
    print(k, {n[:1]: round(v, 3) for n, v in out[k].items() if v > 0.001})
# break-even: weight on C5 at which tiltrotor H overtakes quadplane E (C5 weight moved from/to the others proportionally)
iE, iH = names.index("E Quadplane, dual-tier + RTA"), names.index("H Tiltrotor, dual-tier + RTA")
for w5 in np.linspace(0, 0.4, 401):
    w = W0.copy(); w[:4] = W0[:4] / W0[:4].sum() * (1 - w5); w[4] = w5
    if wsm(w)[iE] >= wsm(w)[iH]:
        out["E_beats_H_when_C5_weight_at_least"] = float(w5); break
print("E >= H when w5 >=", out.get("E_beats_H_when_C5_weight_at_least"))
dump("mcdm", out)
