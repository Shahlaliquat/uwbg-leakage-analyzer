# Leakage-Mechanism Analyzer for Ultrawide-Bandgap Diodes

A physics-based Python tool that identifies which reverse-leakage mechanism
dominates in ultrawide-bandgap (UWBG) diodes, such as AlN Schottky and p-n
diodes, at each temperature and electric field.

## Why this matters
In AlN and Ga2O3 power devices, reverse leakage limits performance. Papers
usually fit each mechanism (Poole-Frenkel, trap-assisted tunneling, etc.) by
hand, one curve at a time. Where two mechanisms overlap, this can bias the
extracted trap energies. This tool fits one physical model to all temperatures
at once and checks the result against physics.

## What it does
1. Converts reverse voltage to electric field using the depletion approximation
   (with punch-through for thin layers).
2. Fits a global model **J = J_PF + J_TAT** to all temperatures simultaneously.
3. Gives parameter uncertainties by residual bootstrap.
4. Draws a **mechanism map** (temperature vs field).
5. Physical check: the dielectric constant from the Poole-Frenkel slope must be
   close to the optical value of the material. This separates Poole-Frenkel from
   Schottky emission.
6. Sensitivity analysis: how results depend on the ionized donor density, which
   is uncertain in AlN because the Si donor is deep.
7. TAT check: fits ln(J) vs 1/E data directly and extracts the trap energy.

**Status:** validated on synthetic data and on digitized Fig. 4(b) and 4(c)
of Cao et al. (2026). The global PF + TAT model works below ~40 V; above that,
another mechanism is needed.

## Validation on synthetic data (known answers)
| Parameter | True | Recovered |
|---|---|---|
| PF trap depth (eV) | 1.20 | 1.200 ± 0.001 |
| PF dielectric constant | 4.6 | 4.62 ± 0.01 |
| TAT trap energy (eV) | 0.40 | 0.400 ± 0.000 |

## Results on published data
Data digitized with WebPlotDigitizer from Fig. 4(c) of:
H. Cao et al., "Impact of high-temperature Ohmic contact annealing process on
AlN Schottky barrier diodes," Appl. Phys. Lett. 129, 011601 (2026).

| Device | Paper | This tool (m* = 0.4 m0) | This tool (m* = 0.48 m0) |
|---|---|---|---|
| B-SBD (BOE only) | 0.52 eV | 0.551 ± 0.004 eV | 0.518 eV |
| BA-SBD (BOE + ALE) | 0.39 eV | 0.410 ± 0.008 eV | 0.386 eV |
| Ratio B / BA | 1.33 | 1.34 | 1.34 |

- The ratio does not depend on the effective mass, and it matches the paper
  within about 1%.
- The paper does not state m*. Its values are recovered with m* ≈ 0.48 m0.
- The BA-SBD data show a slight curvature (R² = 0.990 vs 0.999), which may
  indicate more than one trap level or digitizing error.

![TAT fit](results/fig_tat_check.png)

Run: `python analyzer.py --tat-check data/fig4c.csv --meff 0.4`

### Fig. 4(b): temperature-dependent reverse current (BA-SBDs, 25/75/150 °C)

Run: `python analyze_fig4b.py`

1. **TAT confirmed.** In the 18-38 V region, the ln(J) vs 1/E slope is nearly
   temperature independent: φt = 0.545, 0.515 and 0.541 eV at 25, 75 and 150 °C.
2. **Field conversion inferred.** Matching Fig. 4(b) to Fig. 4(c) gives
   V/E = 184 ± 3 nm, nearly constant: the paper used a linear field
   (E ≈ V/184 nm), not the depletion formula. The paper does not state this.
3. **Window dependence.** φt is 0.47 ± 0.02 eV (18-30 V) and 0.53 ± 0.02 eV
   (18-38 V), consistent with the curvature seen in Fig. 4(c). Only 3-8 points
   per temperature were available.
4. **Model limit.** A global PF + TAT fit does not describe the data above
   ~40 V (RMS 1.0 in ln J), and the PF parameters are unphysical. No evidence
   of Poole-Frenkel emission was found; another effect (e.g. series resistance
   or breakdown onset) dominates at high voltage.

![TAT per temperature](results/fig4b_tat_per_temperature.png)

## Limitations
- Data are digitized from published figures, so they carry digitizing error.
- The electric field depends on the ionized donor density, which is not known
  exactly.
- The model includes only PF and TAT. Other mechanisms (variable-range hopping,
  Fowler-Nordheim) are checked only locally.
- The effective mass is assumed (m* = 0.4 m0); the paper does not state it.
  Permittivity values are typical literature values for AlN.
- Fig. 4(b) analysis uses only 3-8 points per temperature in the low-voltage region.

## How to run
```
pip install -r requirements.txt
python analyzer.py --demo                                  # synthetic test
python analyzer.py --tat-check data/fig4c.csv --meff 0.4   # TAT check
python analyzer.py --data data/my_data.csv                 # full analysis
```

## Author
Shahla Liaquat, BS Physics. Developed with AI assistance for coding; physics
choices, data digitization, validation and interpretation by the author.
