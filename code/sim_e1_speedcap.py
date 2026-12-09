"""E1(a): speed cap derived from sensing range and worst-case latency.

Monte Carlo of obstacle encounters. An obstacle becomes visible at the
current sensing range; the vehicle reacts after a random end-to-end latency
and brakes at a random deceleration. Collision if the stopping distance
exceeds the distance available. Assumptions are stated in the paper.
"""
import numpy as np
from common import style, save, dump, C, cp_ci
import matplotlib.pyplot as plt

rng = np.random.default_rng(1)
N = 50_000
ranges = [30.0, 20.0, 12.0, 8.0]
TAU_MED, TAU_SIG = 0.05, 0.45          # lognormal latency (s)
A_MEAN, A_SD = 6.0, 0.4                # braking deceleration (m/s^2)
TAU_D, A_D, MARGIN = 0.15, 6.0, 3.0    # design values used by the cap

def vmax(r, tau=TAU_D, a=A_D, d=MARGIN):
    return a * (-tau + np.sqrt(tau**2 + 2 * max(r - d, 0) / a))

def encounter(v, r):
    tau = TAU_MED * np.exp(TAU_SIG * rng.normal(size=N))
    a = np.clip(rng.normal(A_MEAN, A_SD, N), 4.0, None)
    r_eff = r - np.abs(rng.normal(0, 0.5, N))          # late detection
    stop = v * tau + v**2 / (2 * a)
    return float(np.mean(stop > r_eff)), float(np.percentile(r_eff - stop, 1))

A_TAIL = A_MEAN - 2.054 * A_SD          # 2nd percentile deceleration
TAU_TAIL = TAU_MED * np.exp(3.09 * TAU_SIG)   # 99.9th percentile latency
policies = {"Fixed 15 m/s": lambda r: 15.0, "Fixed 10 m/s": lambda r: 10.0,
            "Cap, mean values": lambda r: vmax(r, TAU_MED, A_MEAN),
            "Cap, tail values (E1)": lambda r: vmax(r, TAU_TAIL, A_TAIL)}
rows = []
for r in ranges:
    for name, pol in policies.items():
        v = pol(r)
        pc, m1 = encounter(v, r)
        rows.append({"range_m": r, "policy": name, "speed_mps": round(float(v), 2),
                     "collision_prob": pc, "collisions": int(round(pc * N)), "ci95": cp_ci(int(round(pc * N)), N), "p1_margin_m": round(m1, 2),
                     "time_per_km_s": round(float(1000 / v), 1)})
tau_s = TAU_MED * np.exp(TAU_SIG * rng.normal(size=1_000_000))
lat = {"p50": float(np.median(tau_s)), "p99": float(np.percentile(tau_s, 99)),
       "p999": float(np.percentile(tau_s, 99.9))}
dump("e1_speedcap", {"rows": rows, "latency_s": lat, "N_per_cell": N})
for r in rows: print(r)
print(lat)

style()
fig, ax = plt.subplots(figsize=(4.4, 2.9))
rr = np.linspace(4, 40, 200)
ax.plot(rr, [vmax(x, TAU_MED, A_MEAN) for x in rr], "--", color=C["gate"],
        label="Cap from mean latency and braking")
ax.plot(rr, [vmax(x, TAU_TAIL, A_TAIL) for x in rr], "-", color=C["prop"],
        label="Cap from tail values (E1)")
ax.axhline(15, color=C["warn"], lw=1, label="Fixed 15 m/s")
ax.text(5, 16.3, "collision rate at fixed 15 m/s:", fontsize=8, color=C["warn"])
for r in [12.0, 20.0, 30.0]:
    pc = [x for x in rows if x["range_m"] == r and x["policy"] == "Fixed 15 m/s"][0]["collision_prob"]
    ax.plot([r], [15], "o", ms=4.5, color=C["warn"])
    ax.annotate(f"{pc*100:.0f}%", (r, 15), textcoords="offset points", xytext=(0, -9),
                ha="center", fontsize=8, color=C["warn"],
                bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"))
ax.set_xlabel("Effective sensing range r (m)"); ax.set_ylabel("Speed (m/s)")
ax.legend(frameon=False, loc="upper left"); ax.set_ylim(0, 28)
save(fig, "fig_e1_speedcap")
