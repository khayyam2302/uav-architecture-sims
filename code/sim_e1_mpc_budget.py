"""E1(b): bounded-time MPC with shifted-plan and flatness fallback.

Plant: per-axis triple integrator (position, velocity, first-order actuator
lag on acceleration) with Gauss-Markov wind acceleration. Controller: linear
MPC solved with OSQP at 50 Hz. Solver *wall-clock* times are SYNTHETIC
(drawn from a lognormal plus rare contention spikes) so that the effect of
timing policy can be isolated from the speed of this laptop-class machine.
"""
import numpy as np, scipy.sparse as sp, osqp
from common import style, save, dump, C, gauss_markov, boot_ci
import matplotlib.pyplot as plt

DT, TC, N_H = 0.001, 0.02, 15
TAU_A, U_MAX = 0.04, 8.0
T_END = 30.0
BUDGET = 0.005
TS_MED, TS_SIG = 0.003, 0.3
SCEN = {"short spikes": dict(p=0.03, rng=(0.015, 0.080)),
        "long stalls": dict(p=0.004, rng=(0.150, 0.400))}
P_SPIKE, SPIKE = 0.03, (0.015, 0.080)
GUST_SIG, GUST_TAU = 1.5, 0.5

# Discrete model at TC for one axis, state (p, v, a)
Ac = np.array([[0, 1, 0], [0, 0, 1], [0, 0, -1 / TAU_A]]); Bc = np.array([0, 0, 1 / TAU_A])
M = np.zeros((4, 4)); M[:3, :3] = Ac; M[:3, 3] = Bc
from scipy.linalg import expm
Md = expm(M * TC); A = Md[:3, :3]; B = Md[:3, 3]
nx = 3
Q = np.diag([60.0, 4.0, 0.0]); QN = Q * 3; R = 0.02

def build():
    P = sp.block_diag([sp.kron(sp.eye(N_H - 1), Q), QN, sp.eye(N_H) * R], format="csc")
    Ax = sp.kron(sp.eye(N_H), -sp.eye(nx)) + sp.kron(sp.eye(N_H, k=-1), A)
    Bu = sp.kron(sp.eye(N_H), B.reshape(3, 1))
    Aeq = sp.hstack([Ax, Bu])
    Aineq = sp.hstack([sp.csc_matrix((N_H, N_H * nx)), sp.eye(N_H)])
    Acon = sp.vstack([Aeq, Aineq], format="csc")
    l = np.hstack([np.zeros(N_H * nx), -U_MAX * np.ones(N_H)])
    u = np.hstack([np.zeros(N_H * nx), U_MAX * np.ones(N_H)])
    prob = osqp.OSQP()
    prob.setup(P, np.zeros(N_H * nx + N_H), Acon, l, u, verbose=False, warm_starting=True,
               eps_abs=1e-4, eps_rel=1e-4, max_iter=400, polishing=False)
    return prob, l, u

def ref(t):
    Aa, w = 12.0, 0.5
    p = np.array([Aa * np.sin(w * t), Aa * np.sin(w * t) * np.cos(w * t)])
    v = np.array([Aa * w * np.cos(w * t), Aa * w * np.cos(2 * w * t)])
    a = np.array([-Aa * w**2 * np.sin(w * t), -2 * Aa * w**2 * np.sin(2 * w * t)])
    return p, v, a

class Axis:
    def __init__(self):
        self.prob, self.l, self.u = build()
    def solve(self, x0, t0, ax):
        q = np.zeros(N_H * nx + N_H)
        for k in range(N_H):
            p, v, _ = ref(t0 + (k + 1) * TC)
            W = QN if k == N_H - 1 else Q
            q[k*nx:(k+1)*nx] = -W @ np.array([p[ax], v[ax], 0.0])
        l = self.l.copy(); u = self.u.copy()
        l[:nx] = -A @ x0; u[:nx] = -A @ x0
        self.prob.update(q=q, l=l, u=u)
        r = self.prob.solve()
        return r.x[N_H * nx:]

def fallback(x, t):
    """Flatness feedforward plus PD on the reference (gains match MPC bandwidth)."""
    p, v, a = ref(t)
    return np.clip(a + 9.0 * (p - x[:, 0]) + 5.0 * (v - x[:, 1]), -U_MAX, U_MAX)

def run(policy, seed):
    rng = np.random.default_rng(seed)
    n = int(T_END / DT)
    wind = gauss_markov(rng, (2,), n, DT, GUST_TAU, GUST_SIG)
    p0, v0, a0 = ref(0.0)
    x = np.stack([p0, v0, a0], axis=1)                 # (2 axes, 3)
    axes = [Axis(), Axis()]
    u_cmd = a0.copy(); plan = None; plan_idx = 0; misses = 0
    busy_until = -1.0; pending = None; err = []; n_fallback = 0; n_miss = 0
    tick_every = int(round(TC / DT))
    for k in range(n):
        t = k * DT
        if k % tick_every == 0:
            ts = TS_MED * np.exp(TS_SIG * rng.normal())
            if rng.random() < P_SPIKE: ts += rng.uniform(*SPIKE)
            if policy == "ideal":
                plan = np.stack([axes[i].solve(x[i], t, i) for i in range(2)]); u_cmd = plan[:, 0]; plan_idx = 0
            elif policy == "wait":
                if t >= busy_until:                    # solver free: start a new solve
                    sol = np.stack([axes[i].solve(x[i], t, i) for i in range(2)])
                    pending = (t + ts, sol[:, 0]); busy_until = t + ts
                    if ts > TC: n_miss += 1
            elif policy == "budget":
                if ts <= BUDGET:
                    sol = np.stack([axes[i].solve(x[i], t, i) for i in range(2)])
                    pending = (t + ts, sol[:, 0]); plan = sol; plan_idx = 0; misses = 0
                else:
                    n_miss += 1; misses += 1
                    if misses < 3 and plan is not None and plan_idx + 1 < N_H:
                        plan_idx += 1; pending = (t + BUDGET, plan[:, plan_idx])
                    else:
                        n_fallback += 1; pending = (t + BUDGET, fallback(x, t + BUDGET))
        if pending is not None and t >= pending[0] - 1e-12:
            u_cmd = pending[1]; pending = None
        # plant integration (exact enough at 1 ms)
        acc = x[:, 2] + wind[k]
        x[:, 0] += x[:, 1] * DT + 0.5 * acc * DT**2
        x[:, 1] += acc * DT
        x[:, 2] += (np.clip(u_cmd, -U_MAX, U_MAX) - x[:, 2]) * DT / TAU_A
        if k % 10 == 0 and t > 2.0:
            err.append(np.linalg.norm(x[:, 0] - ref(t + DT)[0]))
    e = np.array(err)
    return dict(rms=float(np.sqrt(np.mean(e**2))), p99=float(np.percentile(e, 99)),
                max=float(e.max()), miss_rate=n_miss / (T_END / TC), fallback=n_fallback)

if __name__ == "__main__":
    RUNS = 20
    out = {"settings": dict(runs=RUNS, budget_ms=BUDGET*1000, ts_median_ms=TS_MED*1000,
                            scenarios={k: dict(p=v["p"], ms=[x*1000 for x in v["rng"]]) for k, v in SCEN.items()},
                            gust_sigma=GUST_SIG, gust_tau=GUST_TAU)}
    for scen, cfg in SCEN.items():
        globals().update(P_SPIKE=cfg["p"], SPIKE=cfg["rng"])
        out[scen] = {}
        for pol in ["ideal", "wait", "budget"]:
            rs = [run(pol, s) for s in range(RUNS)]
            d = {k: float(np.mean([r[k] for r in rs])) for k in rs[0]}
            d["max_worst"] = float(np.max([r["max"] for r in rs])); d["per_run_max"] = [r["max"] for r in rs]
            d["per_run_p99"] = [r["p99"] for r in rs]
            out[scen][pol] = d
            print(scen, pol, {k: round(v, 4) for k, v in d.items() if not k.startswith("per_run")})
        for pol in ["wait", "budget"]:
            ex = np.array(out[scen][pol]["per_run_p99"]) - np.array(out[scen]["ideal"]["per_run_p99"])
            out[scen][pol]["excess_p99_mean_cm"] = float(ex.mean() * 100)
            out[scen][pol]["excess_p99_max_cm"] = float(ex.max() * 100)
            out[scen][pol]["excess_p99_mean_cm_ci95"] = boot_ci(ex * 100)
            out[scen][pol]["per_run_excess_p99"] = ex.tolist()
            print(scen, pol, "excess p99 cm mean/max", round(ex.mean()*100, 2), round(ex.max()*100, 2))
    dump("e1_mpc_budget", out)
    style()
    fig, axs = plt.subplots(1, 2, figsize=(4.4, 2.8), sharey=False)
    labels = ["Wait\n(baseline)", "Budget\n(E1)"]
    cols = [C["base"], C["prop"]]
    for ax, scen in zip(axs, SCEN):
        data = [np.array(out[scen][p]["per_run_excess_p99"]) * 100 for p in ["wait", "budget"]]
        bp = ax.boxplot(data, patch_artist=True, widths=0.55, medianprops=dict(color="k", lw=1))
        for b, c in zip(bp["boxes"], cols): b.set_facecolor(c); b.set_alpha(0.8); b.set_edgecolor("#222222")
        ax.set_xticks([1, 2], labels); ax.axhline(0, color="k", lw=0.6); ax.set_title(scen.capitalize())
    axs[0].set_ylabel("Added p99 error (cm)")
    save(fig, "fig_e1_mpc_budget")
