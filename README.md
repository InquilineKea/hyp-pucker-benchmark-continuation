# Hydroxyproline force-field benchmark — continuation

Completed and extended results for the unfinished hydroxyproline force-field benchmark in
[InquilineKea/scienceclaw-hackathon-2026 PR #12](https://github.com/InquilineKea/scienceclaw-hackathon-2026/pull/12)
(head `acfbfe1d`, directory `hyp-forcefield-benchmark`). The original PR is untouched; everything here is a
separate continuation with its own incremental records, raw logs and failure files.

> **Corrected 24 December 2026.** This README first said that ff99SB's 51% endo matches NMR. It does not. The NMR
> reference in `md-pucker/inputs/md_summary.json` is 6% endo for hydroxyproline in the triple helix (`hyp_endo_exp`);
> 58% is proline's value (`pro_endo_exp`). No data or analysis changed.

## What this adds

**1. Complete quantum-chemistry ledger (73/73 planned jobs, zero failures)** — `dft-continuation/`
- Filled the 6 missing gas-phase B3LYP-D3(BJ)/def2-SVP `psi_exo` single points, after reproducing a completed
  control point at original settings (agreement ~1e-10 kcal/mol).
- Filled the remaining 30 planned jobs (`psi_endo`, `phi_exo`, `phi_endo` scans and M06-2X sensitivity).
- Added a 13-point ddCOSMO implicit-water ring-pucker scan.
- Central result: DFT places the endo and exo ring puckers of hydroxyproline within ~0.1 kcal/mol of each
  other (gas and continuum water alike), while four of five tested force fields penalize endo by 2.4-4.7
  kcal/mol as a near-constant offset.

**2. Explicit-water pucker MD on GPU (200 ns total)** — `md-pucker/`
- 10 runs: five force fields (ff99SB, ff14SB, ff19SB, CHARMM36m, CHARMM36mGP) x two independent 20 ns runs
  started from exo and endo pucker states, each in its validated water model, using the PR's exact model
  physics (300 K LangevinMiddle 1/ps, 4 fs with 3 amu hydrogens, 1 bar MC barostat, PME).
- ~100x the sampling of the original benchmark's 0.2-0.3 ns runs; CPU-vs-CUDA energy agreement ~2 ppm.
- Central result: the force fields' endo penalty relative to DFT persists in explicit water, so it is built into the
  force fields and is not a solvation or sampling artifact. The two references disagree about which side is right:
  ff99SB (51% endo) matches the DFT, while ff14SB (4.9%) and ff19SB (3.5%) are close to NMR (6% endo, about
  +1.6 kcal/mol). The NMR value is for the triple helix and these runs are of the isolated dipeptide, so that
  comparison is approximate. CHARMM rings are additionally kinetically
  frozen (6-10 transitions in 38 ns vs 420-1615 for the Amber force fields).

## Key numbers

| force field | endo % (explicit water, 38 ns) | dG(endo-exo) kcal/mol | pucker transitions | gas MM endo-exo kcal/mol |
|---|---:|---:|---:|---:|
| ff99SB | 51.4 +/- 1.9 | -0.03 | 1615 | +0.57 |
| ff14SB | 4.9 +/- 0.2 | +1.77 | 786 | n/a (no endo basin) |
| ff19SB | 3.5 +/- 0.5 | +1.99 | 420 | n/a (no endo basin) |
| CHARMM36m | 0.4 (under-sampled) | +3.3 (large error) | 6 | +4.25 |
| CHARMM36mGP | 0.8 (under-sampled) | +2.9 | 10 | +3.74 |

NMR reference (triple helix, as used by Pantelopulos & Best 2025): 6% endo for hydroxyproline.

DFT reference: endo-exo = +0.06 kcal/mol (gas), -0.25 kcal/mol (ddCOSMO water). These are electronic energy
differences of minima — a different observable from solvated free energies; compared qualitatively, never mixed.

## Reproduce

Each directory is self-contained with its own `README.md` and `reproduce.sh`:

- `cd dft-continuation && ./reproduce.sh` — verifies hashes, analysis, and tests (9 pytest checks);
  `--fresh` recomputes all DFT single points (PySCF, CPU, ~30 min).
- `cd md-pucker && ./reproduce.sh` — verifies hashes, CPU/CUDA platform agreement, analysis and tests;
  `--smoke` adds a 1 ns CUDA run, `--rerun` repeats the full 200 ns (needs a CUDA GPU).

Raw trajectory chunks (299 MB compressed) are attached to the GitHub release rather than the repo itself.

## Honest limitations

- DFT: single points on fixed GFN2-xTB geometries (not DFT-optimized), def2-SVP basis, gas or continuum water.
- MD: CHARMM pucker populations are under-sampled by their own frozen kinetics; reported with exo/endo-start
  agreement rather than as converged values. Whether the errors propagate measurably to a full triple helix
  was not tested.
- The workspace-copy incident documented in `md-pucker/README.md` had no scientific impact (pre-production).

Blog writeup: [humanavianaisymbiosis.wordpress.com](https://humanavianaisymbiosis.wordpress.com/2026/12/13/when-force-fields-freeze-a-ring-what-200-nanoseconds-of-water-reveal-about-hydroxyproline-and-collagen-simulation/)
