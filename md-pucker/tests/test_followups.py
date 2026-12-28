import glob, json, os
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FFS = ["ff99SB", "ff14SB", "ff19SB", "C36m", "C36mGP"]
J = lambda n: json.load(open(os.path.join(ROOT, "results", n)))

def test_no_recorded_failures():
    for f in ("umbrella_failures.jsonl", "helix_failures.jsonl", "md_failures.jsonl"):
        p = os.path.join(ROOT, "results", f)
        if os.path.exists(p):
            assert [json.loads(l) for l in open(p) if l.strip()] == []

def test_umbrella_windows_complete_and_overlapping():
    for d, a in (("md_umbrella", "umbrella_analysis.json"), ("md_umbrella_pro", "umbrella_pro_analysis.json")):
        s = J(a)["summary"]
        for ff in FFS:
            w = sorted(glob.glob(os.path.join(ROOT, d, ff, "win_*.npz")))
            assert len(w) == 15
            for f in w:
                z = np.load(f); assert np.isfinite(z["chi2"]).all() and len(z["chi2"]) >= 1000
            assert s[ff]["n_windows"] == 15 and s[ff]["min_overlap"] > 0.2
            assert abs(s[ff]["dG_first_half"] - s[ff]["dG_second_half"]) < 0.3

def test_umbrella_agrees_with_unbiased_md():
    u, m = J("umbrella_analysis.json")["summary"], J("pucker_md_analysis.json")["force_fields"]
    for ff in FFS:
        assert abs(u[ff]["dG_endo_minus_exo"] - m[ff]["dG_endo_minus_exo_kcal"]) < 0.5, ff
    p = J("pro_vs_hyp.json")["force_fields"]
    for ff in FFS:
        assert abs(p[ff]["PRO"]["umbrella"]["dG_endo_minus_exo"] - p[ff]["PRO"]["unbiased"]["dG_endo_minus_exo"]) < 0.5, ff

def test_helix_and_pull_runs():
    h = J("helix_analysis.json")
    for ff in FFS:
        for pat in (f"helix4_{ff}_seed*", f"helix4_pull_{ff}_seed*"):
            d = glob.glob(os.path.join(ROOT, "md_helix", pat)); assert len(d) == 1
            m = json.load(open(os.path.join(d[0], "meta.json"))); assert m["platform"].startswith("CUDA")
            ch = sorted(glob.glob(os.path.join(d[0], "chunk_*.npz"))); assert ch
            z = np.load(ch[-1]); assert np.isfinite(z["xyz"]).all() and np.isfinite(z["epot"]).all()
        assert h["equilibrium"][ff]["ns_analysed"] >= 17.9
        assert len(h["pulling"][ff]["bins"]) == 5
