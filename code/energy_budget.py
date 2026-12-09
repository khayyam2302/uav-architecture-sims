"""Energy and power budget for the 10 kg electric quadplane (analytic, no simulation).

Every parameter below is an ASSUMPTION stated in the paper (Table XII). The
model is a first-order sizing estimate: cruise power from lift-to-drag ratio,
hover power from momentum theory with a figure of merit, constant avionics and
compute loads, and a fixed mission profile with a go-around and a 20% reserve.
"""
import numpy as np
from common import style, save, dump, C
import matplotlib.pyplot as plt

G, RHO = 9.81, 1.225
BASE = dict(m=10.0, LD=10.0, V=22.0, eta_c=0.65, n_rot=4, d_rot=0.381, FM=0.65, eta_h=0.85,
            avionics=8.0, sensors=18.0, comp_full=25.0, comp_cruise=12.0,
            e_b=220.0, f_b=0.35, dod=0.85, reserve=0.20, wind=5.0,
            t_hover_out=60.0, t_terminal=90.0, t_goaround=60.0, t_hover_ret=30.0, t_land=60.0)

def powers(p):
    W = p["m"] * G
    P_cruise_prop = W * p["V"] / (p["LD"] * p["eta_c"])
    A = p["n_rot"] * np.pi * (p["d_rot"] / 2) ** 2
    P_hover_prop = W ** 1.5 / np.sqrt(2 * RHO * A) / (p["FM"] * p["eta_h"])
    P_cruise = P_cruise_prop + p["avionics"] + p["sensors"] + p["comp_cruise"]
    P_hover = P_hover_prop + p["avionics"] + p["sensors"] + p["comp_full"]
    return dict(P_cruise_prop=P_cruise_prop, P_hover_prop=P_hover_prop, P_cruise=P_cruise, P_hover=P_hover, disk_area=A)

def mission_energy(R_km, p):
    pw = powers(p); R = R_km * 1000
    t_cruise = R / (p["V"] - p["wind"]) + R / (p["V"] + p["wind"])
    t_hover = p["t_hover_out"] + p["t_terminal"] + p["t_goaround"] + p["t_hover_ret"] + p["t_land"]
    E_c = pw["P_cruise"] * t_cruise / 3600; E_h = pw["P_hover"] * t_hover / 3600
    return dict(E_cruise_Wh=E_c, E_hover_Wh=E_h, E_total_Wh=E_c + E_h, t_cruise_min=t_cruise / 60, t_hover_min=t_hover / 60)

def usable_total(p):
    """Usable pack energy: mass x battery fraction x specific energy x usable depth of discharge."""
    return p["m"] * p["f_b"] * p["e_b"] * p["dod"]

def usable(p):
    """Energy available to the mission after holding back the reserve (a fraction of usable energy)."""
    return usable_total(p) * (1 - p["reserve"])

def max_radius(p):
    lo, hi = 0.0, 300.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if mission_energy(mid, p)["E_total_Wh"] <= usable(p) else (lo, mid)
    return lo

if __name__ == "__main__":
    p = dict(BASE); pw = powers(p)
    print({k: round(v, 1) for k, v in pw.items()}, "usable Wh", round(usable(p), 1))
    out = dict(assumptions=BASE, powers=pw, pack_nominal_Wh=p["m"] * p["f_b"] * p["e_b"],
               usable_total_Wh=usable_total(p), reserve_Wh=usable_total(p) * p["reserve"],
               usable_Wh=usable(p), max_radius_km=max_radius(p), missions={},
               definitions="R is the one-way radius; the mission flies R out (headwind) and R back (tailwind), "
                           "2R in total, plus the hover segments; the reserve is held back from usable energy")
    for R in [20, 35, 50]:
        m_ = mission_energy(R, p); m_["remaining_at_landing_Wh"] = usable_total(p) - m_["E_total_Wh"]
        m_["remaining_frac_of_usable"] = m_["remaining_at_landing_Wh"] / usable_total(p)
        m_["endurance_min"] = m_["t_cruise_min"] + m_["t_hover_min"]
        out["missions"][R] = m_; print(R, {k: round(v, 3) for k, v in m_.items()})
    print("max radius km", round(out["max_radius_km"], 1))
    sens = {}
    for name, key, vals in [("lift-to-drag ratio", "LD", [8, 10, 12, 14]), ("battery specific energy (Wh/kg)", "e_b", [180, 220, 260]),
                            ("battery mass fraction", "f_b", [0.30, 0.35, 0.40]), ("cruise speed (m/s)", "V", [18, 22, 26]),
                            ("headwind (m/s)", "wind", [0, 5, 10])]:
        sens[name] = {str(v): max_radius(dict(p, **{key: v})) for v in vals}
        print(name, {k: round(v, 1) for k, v in sens[name].items()})
    out["sensitivity_max_radius_km"] = sens
    # airframe comparison used as evidence for criterion C1 (same mass, battery, avionics)
    frames = {"Multirotor": dict(LD=None), "Quadplane": dict(LD=10), "Tiltrotor": dict(LD=11), "Tailsitter": dict(LD=12)}
    fr = {}
    for nm, d in frames.items():
        q = dict(p, **{k: v for k, v in d.items() if v is not None})
        if nm == "Multirotor":
            # forward flight at 12 m/s assumed to need 85% of hover power (assumption)
            q = dict(q, V=12.0); pwm = powers(q)
            P_cr = 0.85 * pwm["P_hover_prop"] + q["avionics"] + q["sensors"] + q["comp_cruise"]
            q["LD"] = q["m"] * G * q["V"] / ((P_cr - q["avionics"] - q["sensors"] - q["comp_cruise"]) * q["eta_c"])
        fr[nm] = max_radius(q)
    out["airframe_max_radius_km"] = fr; print(fr)
    dump("energy_budget", out)
    style()
    fig, ax = plt.subplots(figsize=(4.4, 2.8))
    fb = np.linspace(0.25, 0.45, 41)
    for eb, ls, col in [(180, ":", C["warn"]), (220, "-", C["prop"]), (260, "--", C["ideal"])]:
        ax.plot(fb * 100, [max_radius(dict(p, f_b=f, e_b=eb)) for f in fb], ls, color=col, label=f"{eb} Wh/kg pack")
    ax.axhspan(20, 35, color=C["light"], alpha=0.5, lw=0); ax.text(45.8, 21.2, "requirement: 20 to 35 km", fontsize=8, ha="right")
    ax.axhline(50, color="0.45", ls=(0, (1, 2)), lw=0.8); ax.text(25.3, 51, "stretch goal: 50 km", fontsize=8)
    ax.set_xlabel("Battery mass fraction (%)"); ax.set_ylabel("Maximum radius (km)")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    save(fig, "fig_energy_radius")
