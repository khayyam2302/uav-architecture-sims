"""Shared plotting style and helpers for the simulation study."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figures", "plots")
os.makedirs(RES, exist_ok=True); os.makedirs(FIG, exist_ok=True)

# Colour-blind-safe palette (Okabe-Ito); markers and line styles also differ
C = {"base": "#555555", "gate": "#E69F00", "prop": "#0072B2", "ideal": "#009E73",
     "warn": "#D55E00", "light": "#E3E3E3", "alt": "#CC79A7"}

def style():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "font.size": 9.5, "axes.labelsize": 9.5, "axes.titlesize": 9.5, "axes.titleweight": "bold",
        "legend.fontsize": 8.5, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
        "text.color": "#1a1a1a", "axes.labelcolor": "#1a1a1a", "xtick.color": "#1a1a1a", "ytick.color": "#1a1a1a",
        "axes.edgecolor": "#333333", "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": "#e3e3e3", "grid.linewidth": 0.6,
        "lines.linewidth": 1.8, "lines.markersize": 5, "figure.dpi": 150, "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03, "pdf.fonttype": 42})

def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".pdf"))
    fig.savefig(os.path.join(FIG, name + ".png"), dpi=400)
    plt.close(fig)

def dump(name, obj):
    with open(os.path.join(RES, name + ".json"), "w") as f:
        json.dump(obj, f, indent=2)

def gauss_markov(rng, shape, n, dt, tau, sigma):
    """First-order Gauss-Markov process (Dryden-like gust), steps along axis 0."""
    out = np.zeros((n,) + shape)
    a = np.exp(-dt / tau); q = sigma * np.sqrt(1 - a * a)
    x = rng.normal(0, sigma, shape)
    for k in range(n):
        x = a * x + q * rng.normal(size=shape)
        out[k] = x
    return out

def boot_ci(x, stat=np.mean, n=2000, alpha=0.05, seed=0):
    """Percentile bootstrap confidence interval of stat(x) over independent runs."""
    rng = np.random.default_rng(seed); x = np.asarray(x)
    bs = np.array([stat(x[rng.integers(0, len(x), len(x))]) for _ in range(n)])
    return [float(np.percentile(bs, 100 * alpha / 2)), float(np.percentile(bs, 100 * (1 - alpha / 2)))]

def cp_ci(k, n, alpha=0.05):
    """Clopper-Pearson exact binomial interval for k events in n trials."""
    from scipy.stats import beta
    lo = 0.0 if k == 0 else beta.ppf(alpha / 2, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1 - alpha / 2, k + 1, n - k)
    return [float(lo), float(hi)]
