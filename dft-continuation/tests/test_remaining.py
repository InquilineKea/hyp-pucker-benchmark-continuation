import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
J = lambda p: [json.loads(l) for l in open(os.path.join(ROOT, p)) if l.strip()]


def test_all_30_remaining_converged_with_logs_and_method_settings():
    rows = J("results/remaining_dft.jsonl")
    assert len(rows) == 30 and len({(r["index"], r["method"]) for r in rows}) == 30
    for r in rows:
        assert r["converged"] and r["status"] == "ok" and r["nbas"] == 252
        assert os.path.getsize(os.path.join(ROOT, r["raw_log"])) > 0
        s = r["method_settings"]
        if r["method"] == "M06-2X/def2-SVP":
            assert (s["xc"], s["disp"], s["grid"]) == ("m062x", None, 4)
        else:
            assert r["method"] == "B3LYP-D3BJ/def2-SVP" and (s["xc"], s["disp"], s["grid"]) == ("b3lyp", "d3bj", 3)


def test_planned_ledger_fully_covered_without_overlap():
    planned = {(j["index"], j["method"]) for j in json.load(open(os.path.join(ROOT, "inputs/dft_planned_jobs.json")))}
    orig = {(r["index"], r["method"]) for r in J("inputs/dft_energies.jsonl")}
    new = {(r["index"], r["method"]) for r in J("results/psi_exo_new_dft.jsonl") + J("results/remaining_dft.jsonl")}
    assert not orig & new and orig | new == planned and len(planned) == 73


def test_all_scans_analysis():
    a = json.load(open(os.path.join(ROOT, "results/all_scans_analysis.json")))
    assert a["n_done"] == 73 and a["not_done"] == []
    assert {k: len(v["x"]) for k, v in a["scans"].items()} == dict(pucker=13, psi_exo=12, psi_endo=12, phi_exo=7, phi_endo=8)
    old = json.load(open(os.path.join(ROOT, "results/psi_exo_analysis.json")))
    assert "M06-2X/def2-SVP" in a["sensitivity"] and old
    assert os.path.exists(os.path.join(ROOT, "figs/fig_all_scans_comparison.png"))
