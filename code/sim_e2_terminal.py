"""E2: terminal descent with wind, gusts, and ground effect.

Vectorised Monte Carlo of a 10 kg hover-mode vehicle modelled as a 3D point
mass with a first-order thrust-vector lag, quadratic drag (wing side area),
Gauss-Markov gusts, a Cheeseman-Bennett ground-effect thrust gain, and noisy
target-relative position. Controllers: unconstrained MPC (equal to a discrete
LQR gain) with saturation; + integral action; + external-force disturbance
observer (DOB). Optional phase gate with go-around (Algorithm 3).
"""
import numpy as np
from scipy.linalg import solve_discrete_are
from common import style, save, dump, C, boot_ci, cp_ci
import matplotlib.pyplot as plt

M, G, RHO = 10.0, 9.81, 1.225
CDA_XY, CDA_Z = 0.25, 0.15
R_ROT = 0.2
DT, CTRL_DT = 0.002, 0.01
TAU_F = 0.06
TILT = np.deg2rad(25)
Z0, HOLD_T, VDESC = 4.0, 4.0, 0.5
GATE_Z, GATE_HOLD, GATE_TOL = 1.0, 1.0, 0.04
MAX_GA = 2

# Discrete LQR per axis on (p, v) with acceleration input at CTRL_DT
Ad = np.array([[1, CTRL_DT], [0, 1]]); Bd = np.array([[0.5 * CTRL_DT**2], [CTRL_DT]])
P = solve_discrete_are(Ad, Bd, np.diag([40.0, 6.0]), np.array([[1.0]]))
K = (np.linalg.solve(Bd.T @ P @ Bd + 1.0, Bd.T @ P @ Ad)).ravel()   # [kp, kv]
KI = 0.35 * K[0]

def simulate(ctrl, wind_mean, n_runs, gate=False, seed=0):
    rng = np.random.default_rng(seed)
    n = n_runs
    heading = rng.uniform(0, 2 * np.pi, n)
    wdir = np.stack([np.cos(heading), np.sin(heading), np.zeros(n)], 1)
    gust_sig = 0.2 * wind_mean + 0.3
    p = np.zeros((n, 3)); p[:, :2] = rng.normal(0, 0.3, (n, 2)); p[:, 2] = Z0
    v = np.zeros((n, 3)); F = np.tile([0, 0, M * G], (n, 1)).astype(float)
    gust = rng.normal(0, 1, (n, 3)) * gust_sig * np.array([1, 1, 0.4])
    bias = rng.normal(0, 0.01, (n, 3)); bias[:, 2] *= 2
    integ = np.zeros((n, 3)); dhat = np.zeros((n, 3))
    phase_t = np.zeros(n); stage = np.zeros(n, int)   # 0 hold, 1 descend, 2 gate hold, 3 climb
    zref = np.full(n, Z0); ga = np.zeros(n, int)
    done = np.zeros(n, bool); diverted = np.zeros(n, bool); td_err = np.full(n, np.nan)
    gate_buf = np.zeros(n); gate_cnt = np.zeros(n)
    meas_p = p + bias; meas_v = v.copy(); Fcmd = F.copy()
    a_gm = np.exp(-DT / 1.0); q_gm = np.sqrt(1 - a_gm**2)
    t = 0.0; steps_ctrl = int(round(CTRL_DT / DT)); k = 0
    while not np.all(done | diverted) and t < 60:
        act = ~(done | diverted)
        # environment
        gust = a_gm * gust + q_gm * rng.normal(0, 1, (n, 3)) * gust_sig * np.array([1, 1, 0.4])
        wind = wind_mean * wdir + gust
        vrel = wind - v
        cda = np.array([CDA_XY, CDA_XY, CDA_Z])
        f_drag = 0.5 * RHO * cda * np.abs(vrel) * vrel
        h = np.clip(p[:, 2], 0.6 * R_ROT, None)
        ge = 1.0 / (1.0 - (R_ROT / (4 * h))**2)
        F += (Fcmd - F) * DT / TAU_F
        Fa = F.copy(); Fa[:, 2] *= ge
        recirc = rng.normal(0, 1, (n, 2)) * 0.04 * M * G * np.exp(-p[:, 2:3] / 0.4)
        f_ext = f_drag.copy(); f_ext[:, :2] += recirc
        acc = (Fa + f_ext) / M - np.array([0, 0, G])
        v[act] += acc[act] * DT; p[act] += v[act] * DT
        # touchdown
        td = act & (p[:, 2] <= 0.0)
        td_err[td] = np.linalg.norm(p[td, :2], axis=1); done |= td
        # DOB uses accelerometer and thrust estimated from rotor speeds (ground effect unmodelled)
        if ctrl == "dob":
            a_meas = acc + rng.normal(0, 0.3, (n, 3))
            f_hat_raw = M * a_meas + M * np.array([0, 0, G]) - F * (1 + rng.normal(0, 0.02, (n, 1)))
            dhat += (f_hat_raw - dhat) * DT / 0.08
        k += 1; t += DT
        if k % steps_ctrl:
            continue
        # sensing at 100 Hz (position noise 1.5 cm, velocity 3 cm/s, per-run bias)
        meas_p = p + bias + rng.normal(0, 0.015, (n, 3)) * np.array([1, 1, 1.5])
        meas_v = v + rng.normal(0, 0.03, (n, 3))
        # mission phase logic (vectorised Algorithm 3)
        phase_t += CTRL_DT
        s0 = act & (stage == 0) & (phase_t >= HOLD_T); stage[s0] = 1; phase_t[s0] = 0
        s1 = act & (stage == 1); zref[s1] = np.maximum(zref[s1] - VDESC * CTRL_DT, -0.3)
        if gate:
            g_in = s1 & (zref <= GATE_Z) & (gate_cnt == 0) ; stage[g_in] = 2; phase_t[g_in] = 0; gate_buf[g_in] = 0
            s2 = act & (stage == 2)
            zref[s2] = GATE_Z
            e_h = np.linalg.norm(meas_p[:, :2], axis=1)
            gate_buf[s2] += e_h[s2]**2
            fin = s2 & (phase_t >= GATE_HOLD)
            ok = fin & (np.sqrt(gate_buf / (GATE_HOLD / CTRL_DT)) < GATE_TOL)
            bad = fin & ~ok
            stage[ok] = 1; gate_cnt[ok] = 1; phase_t[ok] = 0
            ga[bad] += 1; stage[bad] = 3; phase_t[bad] = 0
            div = bad & (ga > MAX_GA); diverted |= div
            s3 = act & (stage == 3)
            zref[s3] = np.minimum(zref[s3] + 1.0 * CTRL_DT, Z0)
            back = s3 & (zref >= Z0); stage[back] = 0; phase_t[back] = HOLD_T - 1.0; gate_cnt[back] = 0
        vz_ref = np.where(stage == 1, -VDESC, 0.0)
        ref_p = np.zeros((n, 3)); ref_p[:, 2] = zref
        ref_v = np.zeros((n, 3)); ref_v[:, 2] = vz_ref
        e_p = ref_p - meas_p; e_v = ref_v - meas_v
        a_cmd = K[0] * e_p + K[1] * e_v
        if ctrl == "int":
            integ += e_p * CTRL_DT; integ = np.clip(integ, -1.0, 1.0); a_cmd += KI * integ
        Fc = M * (a_cmd + np.array([0, 0, G]))
        if ctrl == "dob":
            Fc -= dhat
        # saturation: tilt and total thrust
        Fz = np.clip(Fc[:, 2], 0.3 * M * G, 2.0 * M * G)
        fxy = Fc[:, :2]; lim = Fz * np.tan(TILT)
        nrm = np.linalg.norm(fxy, axis=1); sc = np.minimum(1, lim / np.maximum(nrm, 1e-9))
        Fcmd = np.column_stack([fxy * sc[:, None], Fz])
    return td_err, diverted, ga

if __name__ == "__main__":
    WINDS = [0, 2, 4, 6, 8, 10]; NR = 400
    names = {"lqr": "MPC (no disturbance model)", "int": "MPC + integral", "dob": "MPC + DOB (E2)"}
    res = {c: {} for c in names}
    for c in names:
        for w in WINDS:
            e, dv, ga = simulate(c, w, NR, gate=False, seed=w)
            e = e[~np.isnan(e)]
            res[c][w] = dict(p50=float(np.percentile(e, 50)), p95=float(np.percentile(e, 95)),
                             p95_ci95=boot_ci(e, lambda x: np.percentile(x, 95)),
                             mean=float(e.mean()), n=int(e.size))
            print(c, w, res[c][w])
    gated_all = {}
    for gc in ["int", "dob"]:
      gated = {}
      for w in WINDS:
        e, dv, ga = simulate(gc, w, NR, gate=True, seed=100 + w)
        landed = ~np.isnan(e)
        gated[w] = dict(p95=float(np.percentile(e[landed], 95)), p95_ci95=boot_ci(e[landed], lambda x: np.percentile(x, 95)),
                        go_around_ci95=cp_ci(int(np.sum(ga > 0)), NR), divert_ci95=cp_ci(int(np.sum(dv)), NR), p50=float(np.percentile(e[landed], 50)),
                        go_around_rate=float(np.mean(ga > 0)), divert_rate=float(np.mean(dv)),
                        landed=int(landed.sum()))
        print("gated", gc, w, gated[w])
      gated_all[gc] = gated
    gated = gated_all["dob"]
    dump("e2_terminal", dict(ungated=res, gated=gated_all, runs_per_point=NR,
                             lqr_gain=K.tolist(), assumptions=dict(mass=M, CdA_xy=CDA_XY, rotor_radius=R_ROT,
                             tau_thrust=TAU_F, gust_sigma="0.2*W+0.3 m/s", pos_noise_m=0.015, bias_sd_m=0.01)))
    style()
    fig, ax = plt.subplots(figsize=(4.4, 2.9))
    for c, col, mk in [("lqr", C["base"], "o"), ("int", C["gate"], "s"), ("dob", C["prop"], "^")]:
        y = np.array([res[c][w]["p95"] * 100 for w in WINDS])
        lo = y - np.array([res[c][w]["p95_ci95"][0] * 100 for w in WINDS]); hi = np.array([res[c][w]["p95_ci95"][1] * 100 for w in WINDS]) - y
        ax.errorbar(WINDS, y, yerr=[lo, hi], marker=mk, ms=5, color=col, capsize=2, lw=1.2, label=names[c])
    ax.plot(WINDS, [gated_all["int"][w]["p95"] * 100 for w in WINDS], "--", marker="s", ms=5, color=C["gate"],
            mfc="white", label="MPC + integral + gate")
    ax.plot(WINDS, [gated[w]["p95"] * 100 for w in WINDS], "--", marker="^", ms=5, color=C["prop"],
            mfc="white", label="MPC + DOB + gate (E2)")
    ax.axhline(10, color=C["warn"], lw=0.9, ls=":"); ax.text(0.2, 10.6, "10 cm requirement", fontsize=8, color=C["warn"])
    ax.axvspan(8, 10.4, color=C["light"], alpha=0.5, lw=0); ax.text(9.2, 42.5, "stress range", fontsize=8, ha="center")
    ax.set_xlabel("Mean wind speed (m/s)"); ax.set_ylabel("Touchdown error, 95th pct. (cm)")
    h, l = ax.get_legend_handles_labels(); order = [2, 3, 0, 4, 1]
    ax.legend([h[i] for i in order], [l[i] for i in order], frameon=False, fontsize=8, loc="upper left"); ax.set_ylim(0, 45)
    save(fig, "fig_e2_terminal")
