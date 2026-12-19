"""
Leakage-Mechanism Analyzer for Ultrawide-Bandgap (UWBG) Diodes
===============================================================

What this tool does
-------------------
1. Reads reverse-bias leakage data: temperature T (K), voltage V (V),
   current density J (A/cm^2).
2. Converts voltage to electric field E (V/m) with the depletion approximation.
3. Tests five leakage models on the SAME data, in ln(J) space:
     - Ohmic / hopping      ln J = a + ln E
     - Schottky emission    ln J = a + b*sqrt(E)
     - Poole-Frenkel (PF)   ln J = a + ln E + b*sqrt(E)
     - Trap-assisted tunneling (TAT)   ln J = a + b/E
     - Fowler-Nordheim (FN) ln J = a + 2 ln E + b/E
   Every model has 2 free parameters (a, b), so their errors can be
   compared fairly (same y, same number of parameters).
4. Builds a "mechanism map": which model fits best at each T and E.
5. Extracts physical numbers with bootstrap error bars:
     - TAT trap energy phi_t (eV)
     - PF dielectric constant eps_r  (physical check!)
     - PF trap depth from an Arrhenius plot
6. Optional: forward I-V gives ideality factor n and barrier height phi_B.

Run the demo (synthetic data with KNOWN answers) first:
    python analyzer.py --demo
Then run on your digitized data:
    python analyzer.py --data data/my_data.csv

IMPORTANT: Replace the material parameters below with the values
stated in the paper you analyze, and cite them in your README.
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---------------------------------------------------------------
# Physical constants (SI units)
# ---------------------------------------------------------------
q = 1.602176634e-19      # electron charge (C)
kB = 1.380649e-23        # Boltzmann constant (J/K)
eps0 = 8.8541878128e-12  # vacuum permittivity (F/m)
m0 = 9.1093837015e-31    # electron rest mass (kg)
hbar = 1.054571817e-34   # reduced Planck constant (J s)

# ---------------------------------------------------------------
# Material and device parameters  -> CHANGE to the paper's values
# ---------------------------------------------------------------
PARAMS = {
    "m_eff": 0.4,        # electron effective mass in AlN (units of m0)  [check paper]
    "eps_static": 8.5,   # static relative permittivity of AlN          [check paper]
    "eps_optical": 4.6,  # high-frequency permittivity (~ refractive index^2) [check]
    "N_eff_cm3": 1e17,   # ionized donor density in depletion region (cm^-3) [KEY UNKNOWN]
    "V_bi": 1.5,         # built-in voltage (V)                         [check paper]
    "thickness_cm": 500e-7,  # AlN layer thickness (cm), here 500 nm    [check paper]
    "A_star": 120 * 0.4,     # Richardson constant A* = 120*m_eff (A cm^-2 K^-2)
}


# ===============================================================
# STEP A: voltage -> electric field
# ===============================================================
def field_from_voltage(V_reverse, p=PARAMS):
    """
    Maximum electric field (V/m) at the junction, depletion approximation:
        W     = sqrt( 2*eps_s*(V_bi + V_r) / (q*N) )
        E_max = q*N*W / eps_s = sqrt( 2*q*N*(V_bi + V_r) / eps_s )
    If W is larger than the layer, the layer is fully depleted (punch-through)
    and we use the average field  E ~ (V_bi + V_r) / thickness  instead.
    V_reverse is the magnitude of the reverse voltage (positive number).
    """
    N = p["N_eff_cm3"] * 1e6            # cm^-3 -> m^-3
    eps_s = p["eps_static"] * eps0
    t = p["thickness_cm"] * 1e-2        # cm -> m
    Vtot = p["V_bi"] + np.abs(V_reverse)
    W = np.sqrt(2 * eps_s * Vtot / (q * N))
    E_dep = np.sqrt(2 * q * N * Vtot / eps_s)
    E_full = Vtot / t
    return np.where(W < t, E_dep, E_full), W


# ===============================================================
# STEP B: the five models, written as linear fits in ln(J)
# ===============================================================
# Each model: ln J = a + offset(E) + b * x(E)
MODELS = {
    "Ohmic":    {"x": lambda E: np.zeros_like(E), "offset": lambda E: np.log(E)},
    "Schottky": {"x": lambda E: np.sqrt(E),       "offset": lambda E: 0 * E},
    "PF":       {"x": lambda E: np.sqrt(E),       "offset": lambda E: np.log(E)},
    "TAT":      {"x": lambda E: 1.0 / E,          "offset": lambda E: 0 * E},
    "FN":       {"x": lambda E: 1.0 / E,          "offset": lambda E: 2 * np.log(E)},
}
# Physical sign of b for each model (a fit with the wrong sign is rejected)
SIGN = {"Ohmic": 0, "Schottky": +1, "PF": +1, "TAT": -1, "FN": -1}


def fit_model(name, E, lnJ):
    """Least-squares fit of ln J = a + offset + b*x. Returns a, b, sum of squared errors."""
    m = MODELS[name]
    y = lnJ - m["offset"](E)
    x = m["x"](E)
    if name == "Ohmic":                 # only 'a' is free; b fixed to 0
        a = np.mean(y)
        b = 0.0
        sse = np.sum((y - a) ** 2)
        return a, b, sse
    A = np.vstack([np.ones_like(x), x]).T
    (a, b), *_ = np.linalg.lstsq(A, y, rcond=None)
    sse = np.sum((y - (a + b * x)) ** 2)
    return a, b, sse


def aic(sse, n, k):
    """Akaike Information Criterion for least squares. Lower is better."""
    return n * np.log(sse / n + 1e-300) + 2 * k


def best_model(E, lnJ):
    """Fit all models; return the physically allowed model with lowest AIC."""
    results = {}
    for name in MODELS:
        a, b, sse = fit_model(name, E, lnJ)
        k = 1 if name == "Ohmic" else 2
        ok = (SIGN[name] == 0) or (np.sign(b) == SIGN[name])
        results[name] = {"a": a, "b": b, "sse": sse, "aic": aic(sse, len(E), k), "ok": ok}
    allowed = {n: r for n, r in results.items() if r["ok"]}
    winner = min(allowed, key=lambda n: allowed[n]["aic"])
    return winner, results


# ===============================================================
# STEP C: turn fitted slopes into physics
# ===============================================================
def tat_trap_energy(b, p=PARAMS):
    """
    TAT slope:  b = - 4*sqrt(2 m*) * (q*phi_t)^(3/2) / (3*hbar*q)
    Solve for phi_t (eV).
    """
    m = p["m_eff"] * m0
    val = -3 * hbar * q * b / (4 * np.sqrt(2 * m))
    if val <= 0:
        return np.nan
    return val ** (2 / 3) / q


def pf_dielectric(b, T):
    """
    PF slope at fixed T:  b = (q/kT) * sqrt( q / (pi*eps0*eps_r) )
    Solve for eps_r. A physical PF fit gives eps_r close to the OPTICAL value.
    """
    Vt = kB * T / q
    if b <= 0:
        return np.nan
    return q / (np.pi * eps0 * (b * Vt) ** 2)


def bootstrap(func, E, lnJ, n_boot=500, seed=0):
    """Resample the data points with replacement; return mean and std of func."""
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(E), len(E))
        if len(np.unique(idx)) < 3:
            continue
        v = func(E[idx], lnJ[idx])
        if np.isfinite(v):
            vals.append(v)
    vals = np.array(vals)
    return np.mean(vals), np.std(vals)


# ===============================================================
# STEP D: forward bias (thermionic emission) - optional
# ===============================================================
def forward_TE(V, J, T, p=PARAMS):
    """
    J = J0 * exp(qV / (n kT)) in the linear part of ln J vs V.
      ideality n   = q / (kT * slope)
      barrier phiB = (kT/q) * ln(A* T^2 / J0)
    Pass only the points from the straight part of the forward curve.
    """
    slope, intercept = np.polyfit(V, np.log(J), 1)
    n = q / (kB * T * slope)
    J0 = np.exp(intercept)
    phiB = (kB * T / q) * np.log(p["A_star"] * T ** 2 / J0)
    return n, phiB


# ===============================================================
# Synthetic data: known answers to test the tool
# ===============================================================
def make_synthetic(path):
    """
    Poole-Frenkel with eps_r = 4.6 and trap depth 1.2 eV (strong at high T).
    TAT with phi_t = 0.40 eV (wins at low T and high field).
    3% random noise. The tool should recover these numbers.
    """
    rng = np.random.default_rng(42)
    rows = []
    for T in [300, 350, 400, 450, 500]:
        V = np.geomspace(0.5, 200, 60)   # wide voltage range = wide field range
        E, _ = field_from_voltage(V)
        # PF barrier lowering in volts; multiply by q to get energy (J)
        dphi = np.sqrt(q * E / (np.pi * eps0 * 4.6))
        J_pf = 1e-12 * E * np.exp(-q * (1.2 - dphi) / (kB * T))
        b_tat = -4 * np.sqrt(2 * 0.4 * m0) * (0.40 * q) ** 1.5 / (3 * hbar * q)
        J_tat = 1e-8 * np.exp(b_tat / E)
        J = (J_pf + J_tat) * (1 + 0.03 * rng.standard_normal(len(V)))
        for v, j in zip(V, J):
            rows.append({"T_K": T, "V_reverse": v, "J_A_cm2": abs(j)})
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"Synthetic data written to {path}")
    print("  True answers: PF eps_r = 4.6, PF trap depth = 1.20 eV, TAT phi_t = 0.40 eV")


# ===============================================================
# STEP E: GLOBAL FIT  J = J_PF + J_TAT  across ALL temperatures
# ===============================================================
# One set of physical parameters must explain every curve at once.
# This is much stronger than fitting each curve separately.
from scipy.optimize import least_squares

PNAMES = ["ln_C", "phi_PF_eV", "eps_r_PF", "ln_A", "phi_TAT_eV"]


def components(theta, E, T, p=PARAMS):
    """Return J_PF and J_TAT (A/cm^2) for parameters theta."""
    lnC, phi_pf, eps_r, lnA, phi_t = theta
    dphi = np.sqrt(q * E / (np.pi * eps0 * eps_r))                 # volts
    J_pf = np.exp(lnC) * E * np.exp(-q * (phi_pf - dphi) / (kB * T))
    b = -4 * np.sqrt(2 * p["m_eff"] * m0) * (phi_t * q) ** 1.5 / (3 * hbar * q)
    J_tat = np.exp(lnA) * np.exp(b / E)
    return J_pf, J_tat


def residuals(theta, E, T, lnJ):
    J_pf, J_tat = components(theta, E, T)
    return np.log(J_pf + J_tat + 1e-300) - lnJ


def global_fit(E, T, lnJ, theta0=None):
    if theta0 is None:
        theta0 = [-25, 1.0, 5.0, -20, 0.5]
    lb = [-80, 0.1, 1.0, -80, 0.05]
    ub = [20, 3.0, 20.0, 20, 3.0]
    r = least_squares(residuals, theta0, args=(E, T, lnJ), bounds=(lb, ub),
                      x_scale=[10, 0.5, 2, 10, 0.5])
    rms = np.sqrt(np.mean(r.fun ** 2))
    return r.x, rms


def global_fit_bootstrap(E, T, lnJ, theta_best, n_boot=200, seed=1):
    """Residual bootstrap: add resampled residuals to the best fit, refit."""
    rng = np.random.default_rng(seed)
    res = residuals(theta_best, E, T, lnJ)
    fitted = lnJ + res
    samples = []
    for _ in range(n_boot):
        fake = fitted - rng.choice(res, size=len(res), replace=True)
        th, _ = global_fit(E, T, fake, theta0=theta_best)
        samples.append(th)
    return np.std(np.array(samples), axis=0)


# ===============================================================
# STEP F: LOCAL check, model families in sliding windows
# ===============================================================
FAMILY = {"PF": "Emission", "Schottky": "Emission", "TAT": "Tunneling",
          "FN": "Tunneling", "Ohmic": "Ohmic"}


def schottky_dielectric(b, T):
    """Schottky emission slope: b = sqrt(q/(4 pi eps0 eps_r))/Vt -> eps_r."""
    Vt = kB * T / q
    return q / (4 * np.pi * eps0 * (b * Vt) ** 2) if b > 0 else np.nan


# ===============================================================
# Main analysis
# ===============================================================
def analyze(path, outdir="results", window=10, n_boot=200):
    os.makedirs(outdir, exist_ok=True)
    df = pd.read_csv(path)
    df = df[df["J_A_cm2"] > 0].copy()
    df["E"], df["W"] = field_from_voltage(df["V_reverse"].values)
    df["lnJ"] = np.log(df["J_A_cm2"])
    E, T, lnJ = df["E"].values, df["T_K"].values.astype(float), df["lnJ"].values
    temps = sorted(df["T_K"].unique())

    # ---- 1. Global fit (main result)
    theta, rms = global_fit(E, T, lnJ)
    err = global_fit_bootstrap(E, T, lnJ, theta, n_boot=n_boot)
    J_pf, J_tat = components(theta, E, T)
    df["J_PF_fit"], df["J_TAT_fit"] = J_pf, J_tat
    df["dominant"] = np.where(J_pf > J_tat, "Poole-Frenkel", "TAT")
    pd.DataFrame({"parameter": PNAMES, "value": theta, "std_err": err}).to_csv(
        os.path.join(outdir, "global_fit.csv"), index=False)

    # ---- 2. Local family map (model-free check)
    map_rows = []
    for Tk in temps:
        d = df[df["T_K"] == Tk].sort_values("E")
        Ed, ld = d["E"].values, d["lnJ"].values
        for i in range(0, len(Ed) - window + 1):
            w, _ = best_model(Ed[i:i + window], ld[i:i + window])
            map_rows.append({"T_K": Tk, "E_MVcm": np.mean(Ed[i:i + window]) / 1e8,
                             "family": FAMILY[w]})
    mp = pd.DataFrame(map_rows, columns=["T_K", "E_MVcm", "family"])
    mp.to_csv(os.path.join(outdir, "local_family_map.csv"), index=False)

    # ---- 3. Physical check: PF or Schottky? use the hottest curve, low field
    d = df[df["T_K"] == temps[-1]].sort_values("E")
    em = d[d["dominant"] == "Poole-Frenkel"]
    if len(em) >= 5:
        b_pf = fit_model("PF", em["E"].values, em["lnJ"].values)[1]
        b_s = fit_model("Schottky", em["E"].values, em["lnJ"].values)[1]
        eps_if_pf = pf_dielectric(b_pf, temps[-1])
        eps_if_s = schottky_dielectric(b_s, temps[-1])
    else:
        eps_if_pf = eps_if_s = np.nan

    # ---- print report
    print("\n===== GLOBAL FIT: J = J_PF + J_TAT (all temperatures together) =====")
    for n, v, e in zip(PNAMES, theta, err):
        print(f"  {n:12s} = {v:9.3f} +/- {e:.3f}")
    print(f"  RMS error in ln J = {rms:.3f}  (0.03 means about 3% error in J)")
    print("\n===== PHYSICAL CHECK (hottest curve, emission region) =====")
    print(f"  Optical eps_r of the material : {PARAMS['eps_optical']}")
    print(f"  eps_r if Poole-Frenkel        : {eps_if_pf:.2f}")
    print(f"  eps_r if Schottky emission    : {eps_if_s:.2f}")
    print("  -> The mechanism whose eps_r is closer to the optical value is the physical one.")
    print(f"\nMax depletion width: {df['W'].max()*1e9:.0f} nm "
          f"(layer = {PARAMS['thickness_cm']*1e7:.0f} nm; larger means punch-through)")

    make_figures(df, mp, theta, outdir)
    print(f"\nFigures and tables saved in '{outdir}/'")
    return theta, err


def sensitivity(path, values=(1e15, 1e16, 1e17, 1e18), outdir="results"):
    """How much does phi_TAT depend on the unknown ionized donor density?"""
    rows = []
    base = PARAMS["N_eff_cm3"]
    for N in values:
        PARAMS["N_eff_cm3"] = N
        df = pd.read_csv(path)
        df = df[df["J_A_cm2"] > 0]
        E, _ = field_from_voltage(df["V_reverse"].values)
        th, rms = global_fit(E, df["T_K"].values.astype(float), np.log(df["J_A_cm2"].values))
        rows.append({"N_eff_cm3": N, "phi_TAT_eV": th[4], "phi_PF_eV": th[1],
                     "eps_r_PF": th[2], "rms": rms})
    PARAMS["N_eff_cm3"] = base
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(outdir, "sensitivity_Neff.csv"), index=False)
    print("\n===== SENSITIVITY TO N_eff (field calculation) =====")
    print(out.round(3).to_string(index=False))


# ===============================================================
# Figures
# ===============================================================
FAM_COLORS = {"Emission": "#1f77b4", "Tunneling": "#d62728", "Ohmic": "#7f7f7f"}


def make_figures(df, mp, theta, outdir):
    temps = sorted(df["T_K"].unique())
    cmap = plt.cm.viridis(np.linspace(0, 0.9, len(temps)))

    # Fig 1: data and global fit
    fig, ax = plt.subplots(figsize=(6.5, 4.8))
    for Tk, c in zip(temps, cmap):
        d = df[df["T_K"] == Tk].sort_values("E")
        ax.semilogy(d["E"] / 1e8, d["J_A_cm2"], "o", ms=3, color=c, label=f"{Tk} K")
        ax.semilogy(d["E"] / 1e8, d["J_PF_fit"] + d["J_TAT_fit"], "-", lw=1.2, color=c)
    ax.set_xlabel("Electric field (MV/cm)")
    ax.set_ylabel("Current density (A/cm$^2$)")
    ax.set_title("Leakage data (dots) and global PF + TAT fit (lines)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fig1_global_fit.png"), dpi=200)
    plt.close(fig)

    # Fig 2: mechanism map from the global fit (main figure)
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    Eg = np.linspace(df["E"].min(), df["E"].max(), 200)
    Tg = np.linspace(min(temps), max(temps), 100)
    EE, TT = np.meshgrid(Eg, Tg)
    jp, jt = components(theta, EE, TT)
    ratio = np.log10(jp / jt)
    lim = min(np.nanmax(np.abs(ratio)), 6)
    pc = ax.pcolormesh(EE / 1e8, TT, ratio, cmap="RdBu", vmin=-lim, vmax=lim, shading="auto")
    ax.contour(EE / 1e8, TT, ratio, levels=[0], colors="k", linewidths=1.5)
    cb = fig.colorbar(pc, ax=ax)
    cb.set_label("log$_{10}$(J$_{PF}$ / J$_{TAT}$)")
    ax.text(0.97, 0.05, "blue = Poole-Frenkel dominates\nred = trap-assisted tunneling dominates",
            transform=ax.transAxes, fontsize=8, ha="right", va="bottom",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.85))
    ax.set_xlabel("Electric field (MV/cm)")
    ax.set_ylabel("Temperature (K)")
    ax.set_title("Leakage mechanism map (black line = equal contribution)")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fig2_mechanism_map.png"), dpi=200)
    plt.close(fig)

    # Fig 3: local model-free family map
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for fam, c in FAM_COLORS.items():
        s = mp[mp["family"] == fam]
        if len(s):
            ax.scatter(s["E_MVcm"], s["T_K"], s=40, marker="s", color=c, label=fam)
    ax.set_xlabel("Electric field (MV/cm)")
    ax.set_ylabel("Temperature (K)")
    ax.set_title("Local check: best model family in sliding windows")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fig3_local_family_map.png"), dpi=200)
    plt.close(fig)

    # Fig 4: TAT linearization
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for Tk, c in zip(temps, cmap):
        d = df[df["T_K"] == Tk]
        ax.plot(1e8 / d["E"], d["lnJ"], "o", ms=3, color=c, label=f"{Tk} K")
    ax.set_xlabel("1/E (cm/MV)")
    ax.set_ylabel("ln J")
    ax.set_title("TAT check: curves join a straight line at high field")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fig4_TAT_lnJ_vs_invE.png"), dpi=200)
    plt.close(fig)


# ===============================================================
# TAT CHECK: reproduce a paper's ln(J) vs 1/E fit directly
# ===============================================================
def tat_check(path, outdir="results", m_eff=None):
    """
    Input CSV columns: dataset, invE_cm_per_MV, lnJ
    (digitized from a ln(J) vs 1/E plot, for example Fig. 4(c) of
    Cao et al., APL 129, 011601 (2026)).
    Fits a straight line for each dataset and converts the slope to phi_t.
    """
    os.makedirs(outdir, exist_ok=True)
    if m_eff is not None:
        PARAMS["m_eff"] = m_eff
    df = pd.read_csv(path)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    print(f"\n===== TAT CHECK (m* = {PARAMS['m_eff']} m0) =====")
    rows = []
    for name, d in df.groupby("dataset"):
        x_cmMV = d["invE_cm_per_MV"].values
        y = d["lnJ"].values
        x_SI = x_cmMV * 1e-8                     # 1 cm/MV = 1e-8 m/V
        slope, icpt = np.polyfit(x_SI, y, 1)
        phi = tat_trap_energy(slope)
        # bootstrap error bar
        rng = np.random.default_rng(0)
        boots = []
        for _ in range(500):
            i = rng.integers(0, len(x_SI), len(x_SI))
            if len(np.unique(i)) > 2:
                boots.append(tat_trap_energy(np.polyfit(x_SI[i], y[i], 1)[0]))
        err = np.nanstd(boots)
        r2 = 1 - np.sum((y - (slope * x_SI + icpt)) ** 2) / np.sum((y - y.mean()) ** 2)
        print(f"  {name:12s} phi_t = {phi:.3f} +/- {err:.3f} eV   (R^2 = {r2:.3f}, {len(y)} points)")
        rows.append({"dataset": name, "phi_t_eV": phi, "err_eV": err, "R2": r2})
        ax.plot(x_cmMV, y, "o", ms=4, label=f"{name}: {phi:.2f} eV")
        xx = np.linspace(x_cmMV.min(), x_cmMV.max(), 50)
        ax.plot(xx, slope * xx * 1e-8 + icpt, "--", color="k", lw=1)
    pd.DataFrame(rows).to_csv(os.path.join(outdir, "tat_check.csv"), index=False)
    ax.set_xlabel("1/E (cm/MV)")
    ax.set_ylabel("ln J (A/cm$^2$)")
    ax.set_title("TAT fit of digitized data")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fig_tat_check.png"), dpi=200)
    plt.close(fig)
    print("  phi_t scales as m*^(-1/3): the paper does not state m*, so report your choice.")
    print(f"  Saved {outdir}/tat_check.csv and {outdir}/fig_tat_check.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Leakage-mechanism analyzer")
    parser.add_argument("--demo", action="store_true", help="run on synthetic data")
    parser.add_argument("--data", type=str, help="CSV with columns T_K, V_reverse, J_A_cm2")
    parser.add_argument("--window", type=int, default=10, help="points per window in the map")
    parser.add_argument("--tat-check", type=str, help="CSV with columns dataset, invE_cm_per_MV, lnJ")
    parser.add_argument("--meff", type=float, help="electron effective mass (units of m0)")
    args = parser.parse_args()

    if args.tat_check:
        tat_check(args.tat_check, m_eff=args.meff)
    elif args.demo:
        make_synthetic("data/synthetic.csv")
        analyze("data/synthetic.csv", window=args.window)
        sensitivity("data/synthetic.csv")
    elif args.data:
        analyze(args.data, window=args.window)
        sensitivity(args.data)
    else:
        parser.print_help()
