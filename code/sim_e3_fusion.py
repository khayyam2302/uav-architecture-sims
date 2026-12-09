"""E3: degradation-aware fusion under GNSS outage, slow spoofing, LiDAR
degeneracy, and visual darkness.

Batched 2D error-state-style EKF, state [px, py, vx, vy, bax, bay], IMU-driven
prediction at 50 Hz. Sources: GNSS position (5 Hz), LiDAR-inertial odometry
velocity (10 Hz) with a degeneracy indicator, visual odometry velocity (20 Hz)
with a feature-count indicator. Three filters are compared on identical data:
F0 fixed weights, F1 + chi-square gating, F2 health-weighted (Algorithm 4).
"""
import numpy as np
from common import style, save, dump, C, boot_ci, cp_ci
import matplotlib.pyplot as plt

DT, T_END, V0 = 0.02, 300.0, 15.0
OUT = (60, 120); SPOOF = (150, 210, 0.1); TUNNEL = (230, 260)
DEGEN = TUNNEL; DARK = TUNNEL
SG, SL, SV = 0.8, 0.05, 0.10          # GNSS pos, LIO vel, VIO vel noise
CHI2_2 = 9.21                          # 99% gate, 2 dof
CHI2_1 = 6.63                          # 99% gate, 1 dof (after projection)
PROBATION = 10.0                       # s of capped health after readmission
DEBUG = False

def truth(n):
    t = np.arange(n) * DT
    psi = 0.3 * np.sin(2 * np.pi * t / 120)
    dpsi = 0.3 * 2 * np.pi / 120 * np.cos(2 * np.pi * t / 120)
    v = V0 * np.stack([np.cos(psi), np.sin(psi)], 1)
    a = V0 * dpsi[:, None] * np.stack([-np.sin(psi), np.cos(psi)], 1)
    p = np.cumsum(v * DT, 0)
    return t, p, v, a, psi

def run(R, seed=0):
    rng = np.random.default_rng(seed)
    n = int(T_END / DT); t, p, v, a, psi = truth(n)
    b_true = rng.normal(0, 0.05, (R, 2))
    vio_bias = np.zeros((R, 2))
    names = ["F0", "F1", "F2"]
    X = {f: np.zeros((R, 6)) for f in names}; Pc = {f: np.tile(np.diag([1, 1, .1, .1, .01, .01]), (R, 1, 1)) for f in names}
    for f in names: X[f][:, :2] = p[0]; X[f][:, 2:4] = v[0]
    F = np.eye(6); F[0, 2] = F[1, 3] = DT; F[2, 4] = F[3, 5] = -DT
    Qd = np.diag([0, 0, (0.05 * DT)**2 * 4, (0.05 * DT)**2 * 4, (1e-3)**2 * DT, (1e-3)**2 * DT])
    err = {f: np.zeros((n, R)) for f in names}
    # F2 health state
    excl = np.zeros(R, bool); ok_time = np.zeros(R); bad_time = np.zeros(R)
    win = int(20 / DT); gnss_hist = []; vel_hist = []
    det_time = np.full(R, np.nan); det_err = np.full(R, np.nan)
    readmit_t = np.full(R, -1e9); rej_time = np.zeros(R); n_relock = np.zeros(R); rej_v = np.zeros(R); n_vinfl = np.zeros(R)
    spoof_vec = np.array([-np.sin(0.0), np.cos(0.0)])
    for k in range(1, n):
        tk = t[k]
        b_true += rng.normal(0, 1e-3 * np.sqrt(DT), (R, 2))
        am = a[k] + b_true + rng.normal(0, 0.05, (R, 2))
        for f in names:
            x = X[f]
            x[:, 0:2] += x[:, 2:4] * DT + 0.5 * (am - x[:, 4:6]) * DT**2
            x[:, 2:4] += (am - x[:, 4:6]) * DT
            Pc[f] = F @ Pc[f] @ F.T + Qd
        meas = []   # (name, H(2x6 rows), z (R,2), Rm (R,2,2) per filter computed later, extra)
        # GNSS 5 Hz
        if k % 10 == 0 and not (OUT[0] <= tk < OUT[1]) and not (TUNNEL[0] <= tk < TUNNEL[1]):
            z = p[k] + rng.normal(0, SG, (R, 2))
            if SPOOF[0] <= tk < SPOOF[1]:
                z = z + SPOOF[2] * (tk - SPOOF[0]) * np.array([0.0, 1.0])
            meas.append(("gnss", z))
        if k % 5 == 0:
            vt = v[k].copy()
            lam_min = rng.normal(1.0, 0.1, R)
            that = vt / np.linalg.norm(vt)                       # true along-track direction
            z = vt + rng.normal(0, SL, (R, 2))
            if DEGEN[0] <= tk < DEGEN[1]:
                # registration slips along the corridor: along-track component scaled by 0.2
                z = z + (0.2 - 1.0) * (vt @ that) * that
                lam_min = np.abs(rng.normal(0.05, 0.02, R))
            # eigenvector of the smallest Hessian eigenvalue, as reported by the odometry (2 deg noise)
            ang = np.arctan2(that[1], that[0]) + np.deg2rad(2.0) * rng.normal(size=R)
            u_deg = np.stack([np.cos(ang), np.sin(ang)], 1)
            meas.append(("lio", z, lam_min, u_deg))
        if k % 3 == 0:
            feats = rng.normal(200, 20, R)
            if DARK[0] <= tk < DARK[1]:
                vio_bias += rng.normal(0, 0.3 * np.sqrt(3 * DT), (R, 2)); feats = rng.normal(15, 5, R)
            else:
                vio_bias *= 0.0
            z = v[k] + vio_bias + rng.normal(0, SV, (R, 2))
            meas.append(("vio", z, feats))
        # F2 GNSS consistency monitor: GNSS displacement vs integrated velocity over a 20 s window (8 s minimum span)
        vel_hist.append(X["F2"][:, 2:4].copy())
        if len(vel_hist) > win: vel_hist.pop(0)
        for m in meas:
            kind, z = m[0], m[1]
            if kind == "gnss":
                if gnss_hist and k - gnss_hist[-1][0] > int(10 / DT):
                    # monitor state expires after a long gap: clear old verdicts, re-check from scratch
                    excl[:] = False; bad_time[:] = 0; ok_time[:] = 0; gnss_hist.clear()
                gnss_hist.append((k, z.copy()))
                while gnss_hist and gnss_hist[0][0] < k - win: gnss_hist.pop(0)
            for f in names:
                x, P = X[f], Pc[f]
                if kind == "gnss":
                    H = np.zeros((2, 6)); H[0, 0] = H[1, 1] = 1; Rm = np.tile(np.eye(2) * SG**2, (R, 1, 1)); use = np.ones(R, bool); Rw = Rm
                    if f == "F2":
                        if len(gnss_hist) > 20 and gnss_hist[-1][0] - gnss_hist[0][0] >= int(8 / DT):
                            g_new = np.mean([g for _, g in gnss_hist[-10:]], 0)
                            g_old = np.mean([g for _, g in gnss_hist[:10]], 0)
                            dg = g_new - g_old
                            kc_old = np.mean([kk for kk, _ in gnss_hist[:10]]); kc_new = np.mean([kk for kk, _ in gnss_hist[-10:]])
                            vh = np.array(vel_hist); ks = np.arange(k - len(vel_hist) + 1, k + 1)
                            sel = (ks > kc_old) & (ks <= kc_new)
                            do = vh[sel].sum(0) * DT
                            sig = np.sqrt(2 * SG**2 / 10 + 0.2**2)
                            zs = np.linalg.norm(dg - do, axis=1) / sig
                            h = np.where(zs < 2, 1.0, np.exp(-(zs - 2)))
                            if DEBUG and k % 500 == 0: print(round(tk), np.round(np.percentile(zs,[10,50,90]),2), np.round(np.median(dg-do,0),2))
                            bad_time = np.where(zs > 3, bad_time + 0.2, 0); ok_time = np.where(zs < 2, ok_time + 0.2, 0)
                            newly = (~excl) & (bad_time >= 1.0)
                            if SPOOF[0] <= tk < SPOOF[1] + 10:
                                first = newly & np.isnan(det_time)
                                det_time[first] = tk - SPOOF[0]
                                det_err[first] = np.linalg.norm(x[first, :2] - p[k], axis=1)
                            readmit = excl & (ok_time >= 5.0)
                            readmit_t[readmit] = tk
                            excl |= newly; excl &= ~readmit
                            h = np.where(tk - readmit_t < PROBATION, np.minimum(h, 0.5), h)   # probation
                            Rw = Rm / np.maximum(h, 1e-3)[:, None, None]
                            # lock-out recovery: GNSS self-consistent (zs < 2) but rejected by the gate for 3 s
                            relock = (rej_time >= 3.0) & (zs < 2) & ~excl
                            x[relock, :2] = z[relock]          # current fix (an averaged fix would lag the motion)
                            # re-initialise: position from the current fix; velocity and bias marked uncertain
                            Pr = np.diag([SG**2, SG**2, 1.0, 1.0, 0.01, 0.01])
                            P[relock] = Pr
                            rej_time[relock] = 0; n_relock[relock] += 1
                        else:
                            Rw = Rm
                        use = ~excl
                elif kind == "lio":
                    H = np.zeros((2, 6)); H[0, 2] = H[1, 3] = 1; Rm = np.tile(np.eye(2) * SL**2, (R, 1, 1)); use = np.ones(R, bool)
                    if f == "F2":
                        degen = m[2] < 0.3
                        # project out the eigenvector u of the smallest eigenvalue: R = s^2 (I - u u^T) + big * u u^T
                        # (numerically equivalent to updating only along n = u_perp; gate then has 1 dof)
                        u = m[3]; uu = np.einsum("ri,rj->rij", u, u)
                        Rp = SL**2 * (np.eye(2) - uu) + 1e6 * uu
                        Rm[degen] = Rp[degen]; dof1 = degen
                else:
                    H = np.zeros((2, 6)); H[0, 2] = H[1, 3] = 1; Rm = np.tile(np.eye(2) * SV**2, (R, 1, 1)); use = np.ones(R, bool)
                    if f == "F2":
                        hv = np.clip((m[2] - 30) / 100, 0, 1)
                        use = hv > 0.05; Rw = Rm / np.maximum(hv, 1e-3)[:, None, None]
                if not (f == "F2" and kind in ("gnss", "vio")):
                    Rw = Rm
                y = z - x @ H.T
                S0 = H @ P @ H.T + Rm
                nis = np.einsum("ri,rij,rj->r", y, np.linalg.inv(S0), y)
                if f in ("F1", "F2"):
                    thr = np.full(R, CHI2_2)
                    if f == "F2" and kind == "lio": thr[dof1] = CHI2_1
                    gated = nis >= thr                  # gate on nominal R, before health inflation
                    if f == "F2" and kind == "gnss":
                        rej_time = np.where(use & gated, rej_time + 0.2, np.where(use, 0.0, rej_time))
                    if f == "F2" and kind == "lio":
                        healthy = ~dof1
                        rej_v = np.where(healthy & gated, rej_v + 0.1, np.where(healthy, 0.0, rej_v))
                        infl = rej_v >= 1.0                 # healthy odometry rejected for 1 s: velocity lock-out
                        P[infl, 2, 2] += 1.0; P[infl, 3, 3] += 1.0; P[infl, 4, 4] += 0.01; P[infl, 5, 5] += 0.01
                        rej_v[infl] = 0; n_vinfl[infl] += 1
                        S0 = H @ P @ H.T + Rm
                        nis = np.einsum("ri,rij,rj->r", y, np.linalg.inv(S0), y); gated = nis >= thr
                    use = use & ~gated
                Rm = Rw
                S = H @ P @ H.T + Rm
                Si = np.linalg.inv(S)
                Kg = P @ H.T @ Si
                dx = np.einsum("rij,rj->ri", Kg, y)
                x[use] += dx[use]
                IKH = np.eye(6) - Kg @ H
                Pn = IKH @ P @ np.transpose(IKH, (0, 2, 1)) + Kg @ Rm @ np.transpose(Kg, (0, 2, 1))
                P[use] = Pn[use]
        for f in names:
            err[f][k] = np.linalg.norm(X[f][:, :2] - p[k], axis=1)
    return t, err, det_time, det_err, n_relock, n_vinfl

if __name__ == "__main__":
    R = 40
    t, err, det_t, det_e, n_relock, n_vinfl = run(R, seed=3)
    wins = {"nominal (10-60 s)": (10, 60), "GNSS outage (60-120 s)": OUT, "slow spoofing (150-210 s)": SPOOF[:2],
            "tunnel (230-260 s)": TUNNEL, "after tunnel (260-300 s)": (260, 300)}
    table = {}
    for f in err:
        table[f] = {}
        for wn, (a, b) in wins.items():
            m = (t >= a) & (t < b)
            e = err[f][m]
            per_run = np.sqrt(np.mean(e**2, 0))
            table[f][wn] = dict(rms=float(np.sqrt(np.mean(e**2))), max=float(e.max()),
                                rms_per_run_mean=float(per_run.mean()), rms_per_run_ci95=boot_ci(per_run))
        print(f, {k: (round(v["rms"], 2), round(v["max"], 2)) for k, v in table[f].items()})
    o = (t >= OUT[0]) & (t < OUT[1])
    drift = {f: float(np.max(err[f][o][-1]) ) for f in err}
    dist = V0 * (OUT[1] - OUT[0])
    res = dict(window_errors=table, outage_end_error_max_m=drift, outage_distance_m=dist,
               spoof_detect_time_s=dict(median=float(np.nanmedian(det_t)), max=float(np.nanmax(det_t)), detected=int(np.sum(~np.isnan(det_t))), runs=R),
               spoof_err_at_detect_m=dict(median=float(np.nanmedian(det_e)), max=float(np.nanmax(det_e))))
    print(res["spoof_detect_time_s"], res["spoof_err_at_detect_m"], drift)
    res["locked_out_at_300s_frac"] = {f: float(np.mean(err[f][-1] > 5.0)) for f in err}
    res["relock_events_per_run"] = dict(mean=float(n_relock.mean()), runs_with_relock=int(np.sum(n_relock > 0)),
                                        velocity_reinflations_runs=int(np.sum(n_vinfl > 0)), velocity_reinflations_mean=float(n_vinfl.mean()))
    res["locked_out_ci95"] = {f: cp_ci(int(np.sum(err[f][-1] > 5.0)), R) for f in err}
    res["spoof_detect_time_s"]["median_ci95"] = boot_ci(det_t[~np.isnan(det_t)], np.median)
    res["spoof_detect_rate_ci95"] = cp_ci(int(np.sum(~np.isnan(det_t))), R)
    res["after_tunnel_p50_m"] = {f: float(np.median(err[f][(t >= 270) & (t < 300)])) for f in err}
    print(res["locked_out_at_300s_frac"], res["after_tunnel_p50_m"], res["relock_events_per_run"])
    dump("e3_fusion", res)
    style()
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    for (a, b), lab in [(OUT, "GNSS outage"), (SPOOF[:2], "Slow spoofing"), (TUNNEL, "Tunnel")]:
        ax.axvspan(a, b, color=C["light"], alpha=0.6, lw=0)
        ax.text((a + b) / 2, 0.97, lab, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=8)
    for f, col, lab in [("F0", C["base"], "F0 fixed weights"), ("F1", C["gate"], "F1 + chi-square gating"), ("F2", C["prop"], "F2 health-weighted (E3)")]:
        med = np.median(err[f], 1); hi = np.percentile(err[f], 90, 1)
        ax.plot(t, med, color=col, lw=1.7, label=lab); ax.fill_between(t, med, hi, color=col, alpha=0.18, lw=0)
    ax.set_yscale("log"); ax.set_ylim(0.05, 60); ax.set_xlim(0, T_END)
    ax.set_xlabel("Time (s)"); ax.set_ylabel("Position error (m)")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, 0.88), fontsize=8)
    save(fig, "fig_e3_fusion")
