# DFT follow-ups: Pro and Hyp isomers (studies 1/2) and explicit-water clusters (study 4)

Private continuation; starts from the PR's `results/qm_geometries.json` (SHA-256 e1bf7816..., unchanged copy in
`inputs/`). Nothing here is a free energy: all numbers are electronic energies in kcal/mol.
`./reproduce.sh` verifies and re-analyses; `./reproduce.sh --fresh` recomputes everything.

## Method
- Geometries (`src/build_analogs.py`): the PR exo Hyp geometry is edited (OH -> H, OH moved to the other face of C4,
  or to either face of C3), then GFN2-xTB (tblite 0.8.0) + geomeTRIC 1.1.1 constrained optimisation with the PR's own
  `xtb_opt` (`src/qm_pr.py`, byte-identical copy): psi = 150, H-C-O-H = 180, chi2 restrained for scan points.
- Energies (`src/run_analog_dft.py`): B3LYP-D3(BJ)/def2-SVP DF-RKS, grid 3, conv 1e-9, gas and ddCOSMO (eps 78.3553),
  PySCF 2.15.1. 182 records, all converged, no failures.
- Control: the regenerated trans-4-Hyp minima reproduce the PR's DFT energies within 0.013 kcal/mol.
- Clusters (`src/run_microsolvation.py`): one water placed at each H-bond site, or all five; xTB optimisation with
  the pucker restrained; counterpoise-corrected interaction energy + solute deformation energy.

## Results: endo - exo (minima)
| molecule | gas | ddCOSMO | chi2 = 0 region barrier (gas) |
|---|---:|---:|---:|
| Pro | -1.16 | -0.71 | 2.64 |
| trans-4-Hyp (4R, collagen Y position) | +0.07 | -0.24 | 2.47 |
| cis-4-Hyp (4S) | -7.55 | -6.39 | 8.35 |
| trans-3-Hyp | -2.03 | -1.54 | 3.05 |
| cis-3-Hyp | -0.64 | -0.42 | 2.49 |

cis-4-Hyp endo has an intramolecular OH...O=C hydrogen bond (1.87 A) that the gas phase and a continuum exaggerate;
some of its OH-rotamer restraints also changed the pucker (listed in `results/analog_analysis.json`).
"trans/cis" = OH on the opposite/same ring face as the C-terminal carbonyl, assigned geometrically by the builder.

## Results: one water per site, binding energy (CP-corrected + deformation)
| site | exo | endo | endo - exo |
|---|---:|---:|---:|
| Hyp OH donates to water | -11.15 | -6.99 | +4.16 |
| water donates to Hyp OH | -6.70 | -5.66 | +1.04 |
| water donates to Hyp C=O | -9.88 | -10.68 | -0.81 |
| water donates to Ace C=O | -12.76 | -13.09 | -0.33 |
| five waters, all sites | -47.49 | -45.74 | +1.74 |

In exo the water accepting the Hyp O-H also donates to the preceding (Ace) carbonyl, a bridge that endo cannot form.
The "NMe N-H donates to water" start converged to the same structure as the Ace C=O site.
One optimised placement per site, OH rotamer fixed at 180: these identify candidate interactions, they are not
solvation free energies.

## Dependency audit
`audit/`: geomeTRIC 1.1.1 sdist (SHA-256 c712c410...d1d8b) inspected before install; tblite 0.8.0 binary wheel
(LGPL-3.0-or-later). No network calls on the code path used; calculations run under `env -i` with no credentials.

## Recorded problem
The first microsolvation launch crashed before producing any record (wrong pyscf-dispersion call for the D3 energy);
fixed to `get_dispersion()["energy"]` and rerun from scratch.
