# Explicit-water hydroxyproline pucker MD (GPU continuation)

Private continuation of the hydroxyproline force-field benchmark
(`InquilineKea/scienceclaw-hackathon-2026` PR #12 head `acfbfe1d`, directory `hyp-forcefield-benchmark`).
The original PR checkout is untouched; `hypbench/`, `ff/`, `structures/` here are byte-identical copies
(verified in `inputs_SHA256SUMS.txt`).

## What was run

Explicit-solvent MD of the Ace-Hyp-NMe dipeptide on an NVIDIA Tesla T4 (OpenMM 8.6.1, CUDA platform,
mixed precision), using the PR's exact model physics: 300 K LangevinMiddle 1/ps, 4 fs timestep with
3 amu hydrogens, Monte Carlo barostat 1 bar, PME, each force field with its validated water model
(ff99SB/ff14SB + TIP3P, ff19SB + OPC, C36m/C36mGP + CHARMM-TIP3P).

For each of the 5 force fields, two independent 20 ns production runs (after 100 ps equilibration):
one started from the exo-puckered geometry (`dipeptide`, seed 1) and one from the endo-puckered
geometry (`dipeptide_endo`, seed 2). Total: 200 ns across 10 runs — vs 0.2-0.3 ns single runs in the
original PR. Frames every 0.2 ps; first 1 ns of each run discarded in analysis.

## Layout

- `src/run_md.py` — resumable GPU runner (chunk_*.npz + state.xml per 100 ps; `md_failures.jsonl` for failures)
- `src/check_platforms.py` — CPU vs CUDA(mixed) potential-energy agreement for the identical initial system
- `src/analyze_md.py` — pucker populations, block errors, transitions, free-energy profiles, comparison figure
- `results/pucker_md_analysis.json`, `results/platform_check.json` — machine-readable results
- `figs/fig_pucker_md.png` — PMFs, endo populations, dG(endo-exo) vs DFT
- `md/` — raw trajectory chunks, states and per-run metadata
- `tests/` — integrity, platform, convergence-shape and provenance checks

## Reproduce

`./reproduce.sh` — verifies hashes, platform check, analysis and tests against the saved raw data.
`./reproduce.sh --smoke` adds a 1 ns CUDA run; `--rerun` resumes/repeats the full 200 ns (needs a CUDA GPU).

## Known limitations

- MD populations are solvated free energies at 300 K; the DFT numbers are electronic energy differences of
  gas-phase-geometry minima. They are different observables — compared qualitatively, never mixed.
- CHARMM runs show very few pucker transitions (high effective barrier); their endo populations are lower
  bounds on sampling error, reported with exo/endo-start agreement rather than as converged values.
- The workspace-copy incident: an initial copy produced zero-byte `hypbench` files and one failed smoke test;
  fixed before any production data was generated (no scientific impact).
