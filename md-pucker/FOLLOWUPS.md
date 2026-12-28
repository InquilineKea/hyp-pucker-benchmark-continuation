# Follow-up studies 1, 3, 5, 7 (GPU MD) — see ../dft-followups for studies 2 and 4

All runs: OpenMM 8.6.1 CUDA mixed precision on one Tesla T4, 300 K, 1 bar, 4 fs/HMR, PME, each force field in its
validated water model (ff99SB/ff14SB TIP3P, ff19SB OPC, C36m/C36mGP CHARMM-TIP3P). Zero recorded failures.
Energies in kcal/mol. endo = chi2 < 0.

## Study 3 — umbrella sampling of the Hyp ring pucker (`src/run_umbrella.py`, `src/analyze_umbrella.py`)
15 windows on chi2 (-52.5 to +52.5 deg, 7.5 deg apart, k = 200 kJ/mol/rad^2), 0.1 ns equilibration + 2 ns each,
WHAM (2.5 deg bins), 100 block-bootstrap replicates. Minimum neighbouring-window overlap 0.37-0.50.

| FF | dG(endo-exo) | barrier from exo | barrier from endo | unbiased 38 ns MD dG |
|---|---:|---:|---:|---:|
| ff99SB | 0.00 ± 0.03 | 1.79 | 1.82 | -0.03 |
| ff14SB | +1.71 ± 0.03 | 2.46 | 0.50 | +1.77 |
| ff19SB | +2.00 ± 0.04 | 2.80 | 0.50 | +1.99 |
| C36m | +3.43 ± 0.05 | 6.03 | 2.54 | +3.31 (6 transitions) |
| C36mGP | +2.54 ± 0.05 | 5.24 | 2.66 | +2.87 (10 transitions) |

The barrier is along chi2 only (one ring torsion, not a full pseudorotation coordinate).

## Study 1 — matched Ace-Pro-NMe vs Ace-Hyp-NMe (`src/extra_systems.py`, `src/analyze_pro_vs_hyp.py`)
Pro structure = the PR's Hyp structure with the OH replaced by H; same protocol. Umbrella (as above) plus
2 x 10 ns unbiased MD (exo and endo start).

| FF | dG Pro | dG Hyp | shift from OH | barrier-from-exo Pro / Hyp | unbiased Pro endo % |
|---|---:|---:|---:|---:|---:|
| ff99SB | -0.26 | 0.00 | +0.26 | 2.01 / 1.79 | 58.9 |
| ff14SB | -0.09 | +1.71 | +1.80 | 2.18 / 2.46 | 56.5 |
| ff19SB | -0.23 | +2.00 | +2.23 | 2.02 / 2.80 | 61.5 |
| C36m | +0.73 | +3.43 | +2.70 | 3.15 / 6.03 | 32.0 |
| C36mGP | -0.36 | +2.54 | +2.90 | 2.57 / 5.24 | 60.5 |

DFT electronic-energy shift from the OH (different observable): +1.2 gas, +0.5 ddCOSMO (../dft-followups).

## Study 5 — (Pro-Hyp-Gly)4 triple helix, 20 ns per force field (`src/run_helix.py`, `src/analyze_helix.py`)
Capped 3 x 12-residue helix built with the PR's builder (4 triplets instead of the PR's 3), 1 ns equilibration,
first 2 ns discarded. A weak transverse restraint on the two end centroids (500 kJ/mol/nm^2) keeps the helix along x;
it does not act along the axis. "Interior" = triplets 2-3 of each chain (6 Hyp, 6 Pro).

| FF | interior Hyp endo % | dipeptide Hyp endo % | interior Pro(X) endo % | Hyp flips /residue/ns | interchain Gly-NH...O=C contacts (start 10-11) |
|---|---:|---:|---:|---:|---:|
| ff99SB | 29.9 ± 1.0 | 51.4 | 55.4 | 53.6 | 10.6 |
| ff14SB | 2.5 ± 0.1 | 4.9 | 50.6 | 19.8 | 10.8 |
| ff19SB | 1.2 ± 0.1 | 3.5 | 46.3 | 9.9 | 10.8 |
| C36m | 0.3 ± 0.1 | 0.4 | 16.8 | 0.11 | 10.5 |
| C36mGP | 1.3 ± 0.1 | 0.8 | 43.6 | 0.56 | 9.9 |

The helix stays intact in all five. CHARMM Hyp values rest on a handful of flips and are not converged.
Against the triple-helix NMR reference in `inputs/md_summary.json` (Hyp 6 % endo, Pro 58 % endo): for Hyp, ff14SB,
ff19SB and both CHARMM sets are within a few percent while ff99SB (30 %) is far too high; for Pro, ff99SB and ff14SB
are closest and C36m (17 %) is far too low. This is the like-for-like comparison the dipeptide runs could not give.

## Study 7 — pulling the same helix (`src/run_helix.py --pull 0.05`)
Spring (1000 kJ/mol/nm^2) between the end centroids, target length increased at 0.05 nm/ns for 10 ns (0.5 nm).
This rate is many orders of magnitude faster than experiment; one ramp per force field, no replicates.
The helix is stiffer than the spring, so it reached only 5-6 % mean strain at 480-550 pN (last fifth of the ramp).

| FF | interior Hyp endo %, first -> last fifth | interior Pro endo % | Hyp phi (deg) |
|---|---:|---:|---:|
| ff99SB | 28.6 -> 38.5 | 58.4 -> 66.8 | -60.7 -> -65.7 |
| ff14SB | 3.1 -> 3.9 | 50.2 -> 65.9 | -59.2 -> -62.2 |
| ff19SB | 1.2 -> 1.2 | 49.2 -> 52.2 | -54.3 -> -56.7 |
| C36m | 0.0 -> 0.8 | 16.0 -> 20.1 | -43.0 -> -44.1 |
| C36mGP | 5.1 -> 6.8 | 44.0 -> 46.5 | -55.4 -> -58.2 |

No interchain contact loss in this strain range. Where rings can flip (ff99SB Hyp; Pro in ff99SB/ff14SB) the endo
population rises with strain; where Hyp is locked exo it does not respond.

## Limits
Single seed per helix run; 12-residue chains with free ends; short windows (2 ns); pulling far from equilibrium;
Pro and helix structures are model-built, not experimental. Raw helix/Pro trajectories are in the release bundle,
not in git.
