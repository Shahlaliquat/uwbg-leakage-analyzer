"""
Analysis of digitized Fig. 4(b) (BA-SBDs, 25/75/150 C) and Fig. 4(c) of
Cao et al., Appl. Phys. Lett. 129, 011601 (2026).

Steps
1. Infer how the paper converted voltage to electric field, by matching the
   25 C current in Fig. 4(b) to ln(J) vs 1/E in Fig. 4(c).
2. Test the TAT signature: the ln(J) vs 1/E slope should be (almost) the
   same at every temperature.
3. Show how the extracted trap energy depends on the voltage window chosen.

Run:  python analyze_fig4b.py
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from analyzer import tat_trap_energy, PARAMS

os.makedirs("results", exist_ok=True)
PARAMS["m_eff"] = 0.4
df = pd.read_csv("data/fig4b_BA_SBD.csv")          # T_K, V_reverse, I_A, J_A_cm2
c = pd.read_csv("data/fig4c.csv")
ba = c[c.dataset == "BA-SBD"]

# ---- 1. infer the paper's field conversion
d = df[df.T_K == df.T_K.min()].sort_values("V_reverse")
lnJ, V = np.log(d.J_A_cm2.values), d.V_reverse.values
inside = (ba.lnJ >= lnJ.min()) & (ba.lnJ <= lnJ.max())     # no extrapolation
Vm = np.interp(ba.lnJ[inside], lnJ, V)
Em = 1 / ba.invE_cm_per_MV[inside].values                  # MV/cm
w_nm = Vm / (Em * 1e6) * 1e7
print("===== 1. FIELD CONVERSION USED IN THE PAPER (inferred) =====")
print(f"  V/E = {w_nm.mean():.0f} +/- {w_nm.std():.0f} nm over {Vm.min():.0f}-{Vm.max():.0f} V")
print("  Nearly constant V/E means a linear field, E ~ V / w,")
print("  not the depletion formula (which would give E ~ sqrt(V)).")
W = w_nm.mean() * 1e-9                                     # m

# ---- 2 and 3. TAT slope per temperature, for two voltage windows
rows = []
fig, ax = plt.subplots(figsize=(6.5, 4.8))
cols = {298.15: "#1b5e20", 348.15: "#689f38", 423.15: "#c0ca33"}
print("\n===== 2-3. TAT ENERGY PER TEMPERATURE (E = V / w) =====")
for vmax in (30, 38):
    for T, g in df.groupby("T_K"):
        g = g[(g.V_reverse >= 18) & (g.V_reverse <= vmax)]
        E = g.V_reverse.values / W
        y = np.log(g.J_A_cm2.values)
        b, a0 = np.polyfit(1 / E, y, 1)
        phi = tat_trap_energy(b)
        rows.append({"window_V": f"18-{vmax}", "T_C": T - 273.15, "n": len(y), "phi_t_eV": phi})
        print(f"  window 18-{vmax} V  T = {T-273.15:4.0f} C  n = {len(y)}  phi_t = {phi:.3f} eV")
        if vmax == 38:
            ax.plot(1e8 / E, y, "o", color=cols.get(T, "k"), label=f"{T-273.15:.0f} C: {phi:.2f} eV")
            xx = np.linspace(E.min(), E.max(), 50)
            ax.plot(1e8 / xx, b / xx + a0, "--", color=cols.get(T, "k"), lw=1)
res = pd.DataFrame(rows)
res.to_csv("results/fig4b_tat_per_temperature.csv", index=False)
ax.set_xlabel("1/E (cm/MV)")
ax.set_ylabel("ln J (A/cm$^2$)")
ax.set_title("BA-SBD, 18-38 V: nearly the same slope at all temperatures")
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig("results/fig4b_tat_per_temperature.png", dpi=200)
for wdw, g in res.groupby("window_V"):
    print(f"  window {wdw} V: mean phi_t = {g.phi_t_eV.mean():.3f} eV, spread +/- {g.phi_t_eV.std():.3f} eV")
print("\nSaved results/fig4b_tat_per_temperature.csv and .png")
