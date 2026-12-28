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

## Follow-up studies (28 December 2026)

Six follow-ups, zero failed runs. Details and limits: [`md-pucker/FOLLOWUPS.md`](md-pucker/FOLLOWUPS.md) (GPU MD)
and [`dft-followups/README.md`](dft-followups/README.md) (DFT). Energies in kcal/mol.

| study | result |
|---|---|
| Umbrella sampling of the Hyp pucker (15 windows x 2 ns, WHAM) | dG(endo-exo): ff99SB 0.00, ff14SB +1.71, ff19SB +2.00, C36m +3.43, C36mGP +2.54 (± 0.03-0.05), confirming the unbiased MD. Barrier out of exo: 1.8-2.8 (Amber), 5.2-6.0 (CHARMM). |
| Matched Pro vs Hyp dipeptide | Plain Pro is near-balanced in all five (-0.4 to +0.7). The 4-OH shifts the balance toward exo by +0.3 (ff99SB), +1.8/+2.2 (ff14SB/ff19SB), +2.7/+2.9 (C36m/C36mGP); DFT electronic-energy shift +1.2 gas, +0.5 ddCOSMO. The force-field differences sit in the hydroxyl parameters. |
| Explicit-water DFT clusters | In exo one water bridges the Hyp O-H and the preceding carbonyl; endo cannot form it. That water binds exo 4.2 more strongly; a five-water cluster favours exo by 1.7. Continuum water misses this. |
| (Pro-Hyp-Gly)4 triple helix, 20 ns x 5 | Interior Hyp endo: ff99SB 29.9 %, ff14SB 2.5 %, ff19SB 1.2 %, C36m 0.3 %, C36mGP 1.3 % (NMR 6 %). Interior Pro endo: 55.4, 50.6, 46.3, 16.8, 43.6 % (NMR 58 %). Helix intact in all. |
| Pulling the helix (to 5-6 % strain, ~500 pN) | Endo population rises with strain only where rings can flip: ff99SB Hyp 29 -> 39 %, Pro 58 -> 67 %; ff14SB Pro 50 -> 66 %; exo-locked Hyp does not respond. One fast ramp per force field. |
| 3-Hyp / 4-Hyp stereoisomers, DFT only | endo-exo gas / ddCOSMO: trans-4-Hyp +0.07 / -0.24, cis-4-Hyp -7.55 / -6.39 (intramolecular H-bond), trans-3-Hyp -2.03 / -1.54, cis-3-Hyp -0.64 / -0.42, Pro -1.16 / -0.71. |

**Revised reading.** The gas and continuum DFT reference understates the exo preference of Hyp in water (explicit
waters add roughly 1-2 kcal/mol), and in the triple helix ff14SB and ff19SB are close to the NMR Hyp value while
ff99SB is far too endo. So ff99SB is not the best description of Hyp; it under-stabilises exo. ff14SB/ff19SB are
about right for populations. CHARMM36m/36mGP over-stabilise exo by a further 1-1.5 kcal/mol and, more importantly,
have a 5-6 kcal/mol barrier that freezes the ring; C36m also gets Pro wrong in the helix (17 % endo vs 58 %).

Reproduce: `cd md-pucker && ./reproduce.sh` (now also re-runs the follow-up analyses; needs the raw trajectories from
the `v1.1-followups` release: `tar xzf hyp_followups_raw_md.tar.gz --strip-components=1 -C md-pucker`; the original Hyp dipeptide trajectories under `md/dipeptide_*` come from `hyp_pucker_md_bundle.tar.gz` in `v1.0-results`) and `cd dft-followups && ./reproduce.sh`.

## Key numbers (original continuation)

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
  agreement rather than as converged values. The follow-up helix runs are 20 ns, single seed, 12-residue chains.
- The workspace-copy incident documented in `md-pucker/README.md` had no scientific impact (pre-production).

Blog writeup: [humanavianaisymbiosis.wordpress.com](https://humanavianaisymbiosis.wordpress.com/2026/12/13/when-force-fields-freeze-a-ring-what-200-nanoseconds-of-water-reveal-about-hydroxyproline-and-collagen-simulation/)
