"""Verification tests for the Ace-Hyp-NMe psi_exo DFT continuation."""
import hashlib
import json
import os
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INPUTS = os.path.join(ROOT, "inputs")
RESULTS = os.path.join(ROOT, "results")
FIGS = os.path.join(ROOT, "figs")
EXPECTED_MISSING = {15, 17, 19, 21, 23, 25}


def load_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def test_input_sha256_integrity():
    sums_path = os.path.join(INPUTS, "SHA256SUMS.txt")
    assert os.path.exists(sums_path)
    for line in open(sums_path, "r", encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        expected, fname = line.split()
        actual = hashlib.sha256(open(os.path.join(INPUTS, fname), "rb").read()).hexdigest()
        assert actual == expected, f"Hash mismatch for {fname}"


def test_control_reproduction_matches_original():
    ctrl = load_jsonl(os.path.join(RESULTS, "control_reproduction.jsonl"))
    assert len(ctrl) >= 1
    r = ctrl[0]
    assert r["index"] == 16 and r["scan"] == "psi_exo" and r["label"] == "+180"
    assert r["method"] == "B3LYP-D3BJ/def2-SVP"
    assert r["converged"] is True and r["status"] == "ok"
    assert r["nbas"] == 252
    assert abs(r["delta_e_tot_kcal"]) < 1e-6
    assert abs(r["delta_e_disp_hartree"]) < 1e-9
    log_path = os.path.join(ROOT, r["raw_log"])
    assert os.path.exists(log_path)
    assert "converged SCF energy" in open(log_path, "r", encoding="utf-8").read()


def test_all_six_missing_points_converged_and_logged():
    rows = load_jsonl(os.path.join(RESULTS, "psi_exo_new_dft.jsonl"))
    by_idx = {r["index"]: r for r in rows}
    assert set(by_idx.keys()) == EXPECTED_MISSING
    for idx in EXPECTED_MISSING:
        r = by_idx[idx]
        assert r["scan"] == "psi_exo"
        assert r["method"] == "B3LYP-D3BJ/def2-SVP"
        assert r["converged"] is True and r["status"] == "ok"
        assert r["nbas"] == 252
        assert r["seconds"] > 0
        assert r["versions"]["pyscf"]
        assert r["versions"]["pyscf_dispersion"]
        log_path = os.path.join(ROOT, r["raw_log"])
        assert os.path.exists(log_path)
        assert "converged SCF energy" in open(log_path, "r", encoding="utf-8").read()


def test_failures_log_exists_and_empty():
    fail_path = os.path.join(RESULTS, "failures.jsonl")
    assert os.path.exists(fail_path)
    assert load_jsonl(fail_path) == []


def test_analysis_completeness_and_prior_consistency():
    an = json.load(open(os.path.join(RESULTS, "psi_exo_analysis.json"), "r", encoding="utf-8"))
    prior = json.load(open(os.path.join(INPUTS, "qm_vs_mm.json"), "r", encoding="utf-8"))
    assert an["n_psi_exo_planned"] == 12
    assert an["n_psi_exo_completed"] == 12
    assert an["missing_indices"] == []

    # Exact reproduction of prior 6-point RMSEs
    for ff, val in prior["scans"]["psi_exo"]["rmse"].items():
        assert np.isclose(an["stats_prior_6pt"]["rmse"][ff], val, atol=1e-12)

    # Largest verified discrepancy is CHARMM36m at psi=-90 (idx=19, new)
    ld = an["largest_discrepancy_overall"]
    assert ld["ff"] == "C36m"
    assert ld["index"] == 19 and ld["psi"] == -90.0 and ld["source"] == "new"
    assert np.isclose(ld["mm_minus_dft_kcal"], 3.7928, atol=1e-3)

    # Strict ranking protocol unchanged; RMSE spread widened beyond 0.45 kcal/mol
    assert an["ranking_impact"]["strict_order_unchanged"] is True
    assert an["stats_completed_12pt"]["rmse_spread_kcal"] > 0.65

    # Outputs exist
    assert os.path.exists(os.path.join(RESULTS, "psi_exo_table.csv"))
    assert os.path.exists(os.path.join(FIGS, "fig_psi_exo_12pt_comparison.png"))


def test_runner_is_idempotent_resumable():
    proc = subprocess.run(
        [sys.executable, os.path.join(ROOT, "src", "run_psi_exo_dft.py"), "--mode", "missing", "--root", ROOT],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "ran=0 remaining_indices=[]" in proc.stdout
