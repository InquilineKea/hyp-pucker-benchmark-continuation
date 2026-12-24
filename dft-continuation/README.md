# Hydroxyproline `psi_exo` Gas-Phase DFT Continuation

Private continuation of `InquilineKea/scienceclaw-hackathon-2026` PR #12 (`acfbfe1d283481686c2b429f9cb16d7eea8ffce1`, `hyp-forcefield-benchmark`), completing the 6 missing gas-phase `B3LYP-D3(BJ)/def2-SVP` single points along the Ace-Hyp-NMe `psi_exo` scan (`indices 15, 17, 19, 21, 23, 25`) without modifying the original PR records.

## Method & Control Verification

- **Settings:** Exact match to `hypbench/qm.py:dft_sp` and `scripts/04_dft.py` — DF-RKS `xc="b3lyp"`, `basis="def2-svp"`, `disp="d3bj"`, `grids.level=3`, `conv_tol=1e-9`, `nbas=252`.
- **Software versions:** Python 3.10.12, `pyscf==2.15.1`, `pyscf-dispersion==1.7.0`, `numpy==2.2.6`, `scipy==1.15.3` (installed from binary wheels in an isolated venv; executed offline with `env -i` and no credentials).
- **Control (`index=16`, `psi_exo/+180`):** Reproduced `e_tot = -648.0486185224 Ha` vs original `-648.0486185224 Ha` (`ΔE = -2.85e-10 kcal/mol`, `ΔE_disp = 0.0 Ha`, converged in 12 cycles, `20.86 s` on 8 CPU cores vs `113.2 s` originally).
- **Missing 6 points:** All 6 (`indices 15, 17, 19, 21, 23, 25`) converged in `20.3–24.4 s` each (`136.3 s` total), 0 failures (`results/failures.jsonl` empty).

## Key Findings

- **Largest verified discrepancy:** `CHARMM36m` (`C36m`) at `ψ = -90°` (`index=19`, newly computed): `MM = +12.91 kcal/mol` vs `DFT = +9.11 kcal/mol` → **`+3.79 kcal/mol`** (exceeding the prior 6-point max of `+3.56 kcal/mol` at `ψ = -120°`).
- **12-point RMSE (kcal/mol, ref `index=0` `minimum/exo`):** `C36mGP` `1.45` (was `1.57`), `ff19SB` `1.60` (was `1.61`), `ff99SB` `1.71` (was `1.82`), `ff14SB` `1.85` (was `1.99`), `C36m` `2.11` (was `1.98`).
- **Ranking impact:**
  - Under the strict prior protocol (`scripts/10_rank.py`), `dft_psi_scan_rmse_kcal` is **unranked**, so the 6-criterion ranking (`ff14SB > ff99SB = ff19SB > C36mGP > C36m`) is **unchanged**.
  - However, completing all 12 points widens the RMSE spread from **`0.419`** to **`0.664 kcal/mol`**, weakening `10_rank.py`'s original rationale for excluding `psi_exo` ("within `0.45 kcal/mol`"). If `psi_exo` RMSE were added as a 7th ranked criterion (`tol = 0.1 kcal/mol`), `ff14SB` stays #1, `ff19SB` breaks its tie with `ff99SB` for #2, and `C36m` remains #5 (`C36m` also drops behind `ff14SB` to worst on `psi_exo` itself).
- **Convention note:** Relative energies use `index=0` (`minimum/exo`, `χ2` free) as zero, matching `scripts/07_analyze.py`. At `index=15` (`psi_exo/+150`, `χ2` restrained to `29.77°`), DFT differs by `-0.0002 kcal/mol` while `C36m`/`C36mGP` sit `+0.30`/`+0.27 kcal/mol` above `index=0` because CHARMM's exo minimum lies at `χ2 ≈ 36.9°`.

## One-Command Reproduction

```bash
chmod +x reproduce.sh
./reproduce.sh          # verify inputs, check resumable DFT results, regenerate analysis/plot & run pytest
./reproduce.sh --fresh  # recompute control + all 6 missing DFT single points from scratch (~2.6 min on 8 cores)
```

## Bundle Contents

- `inputs/`: Read-only copies of original PR #12 input JSON/JSONL files + `SHA256SUMS.txt`
- `src/run_psi_exo_dft.py`: Resumable DF-RKS B3LYP-D3(BJ)/def2-SVP runner
- `src/analyze_psi_exo.py`: 12-point comparison, discrepancy, ranking sensitivity, CSV & figure generator
- `results/control_reproduction.jsonl`, `results/psi_exo_new_dft.jsonl`, `results/failures.jsonl`: Separate raw DFT records & failure log
- `results/logs/*.scf.log`: Complete raw PySCF SCF output logs for control + all 6 new points
- `results/psi_exo_analysis.json`, `results/psi_exo_table.csv`: Structured analysis & 12-point energy table
- `figs/fig_psi_exo_12pt_comparison.png`: 12-point relative-energy & signed-error comparison figure
- `tests/test_psi_exo_continuation.py`: Pytest verification suite
- `reproduce.sh`: One-command isolated offline reproduction script

## Extension: the 30 remaining planned DFT jobs (73/73 ledger complete)

Run with `src/run_remaining_dft.py` (resumable; records in `results/remaining_dft.jsonl`, raw SCF logs in
`results/logs/remaining_*`, failures in `results/failures.jsonl` — empty). All 30 converged, `nbas=252`:
27 B3LYP-D3(BJ)/def2-SVP (`psi_endo` 12, `phi_exo` 7, `phi_endo` 8; 21-41 s each) and 3 M06-2X/def2-SVP
(grid 4, no D3; 55-62 s each; used only in the sensitivity table, never mixed into a scan curve).
Analysis: `src/analyze_all.py` -> `results/all_scans_analysis.json`, `results/all_scans_table.csv`,
`figs/fig_all_scans_comparison.png`.

RMSE vs DFT (kcal/mol, zero at index 0 = exo minimum; in brackets: shape-only, mean offset removed):

| scan | n | ff99SB | ff14SB | ff19SB | C36m | C36mGP |
|---|---:|---:|---:|---:|---:|---:|
| psi_exo | 12 | 1.71 (1.54) | 1.85 (1.64) | 1.60 (1.41) | 2.11 (1.52) | 1.45 (1.21) |
| psi_endo | 12 | 1.53 (1.25) | 3.23 (1.23) | 3.08 (1.46) | 4.45 (0.73) | 3.76 (0.95) |
| phi_exo | 7 | 0.34 (0.32) | 0.71 (0.57) | 1.01 (0.85) | 1.30 (1.14) | 0.86 (0.63) |
| phi_endo | 8 | 0.80 (0.42) | 2.85 (0.39) | 2.96 (0.09) | 4.10 (0.57) | 3.88 (0.23) |

- Largest discrepancy overall: ff14SB at psi_endo +90 (index 35), +5.51 kcal/mol.
- The endo-scan errors are mostly a constant endo penalty (2.4-4.7 kcal/mol in every FF except ff99SB), not a
  backbone-shape error: DFT keeps endo within 1 kcal/mol of exo at every psi.
- The +60/+90 psi under-stabilisation (C7 H-bond region) appears in both puckers, so it is not pucker-specific.
- Endo-minus-exo / chi2=0 barrier (kcal/mol): B3LYP-D3BJ/SVP 0.06 / 2.42, PBE0-D3BJ/SVP 0.11 / 2.50,
  B3LYP-D3BJ/TZVP 0.40 / 2.08, M06-2X/SVP (new) 0.30 / 2.82. Method spread is about 0.3-0.7 kcal/mol.
- The original 6-criterion ranking is not recomputed; these scans were not ranked criteria. ff99SB is best or tied on
  4 of the 5 gas-phase scans, which conflicts with ff14SB's overall first place (earned on the MD criteria).
