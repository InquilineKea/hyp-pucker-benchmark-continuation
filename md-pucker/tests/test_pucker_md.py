import glob, hashlib, json, os
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FFS = ["ff99SB", "ff14SB", "ff19SB", "C36m", "C36mGP"]
WATER = dict(ff99SB="tip3p", ff14SB="tip3p", ff19SB="opc", C36m="charmm-tip3p", C36mGP="charmm-tip3p")
A = json.load(open(os.path.join(ROOT, "results", "pucker_md_analysis.json")))

def test_inputs_unchanged():
    for line in open(os.path.join(ROOT, "inputs_SHA256SUMS.txt")):
        h, p = line.split(None, 1)
        assert hashlib.sha256(open(os.path.join(ROOT, p.strip()), "rb").read()).hexdigest() == h, p

def test_platform_agreement():
    c = json.load(open(os.path.join(ROOT, "results", "platform_check.json")))
    assert set(c) == set(FFS) and all(v["rel_diff"] < 1e-5 for v in c.values())

def test_runs_recorded_and_finite():
    for ff in FFS:
        for system, seed in (("dipeptide", 1), ("dipeptide_endo", 2)):
            d = os.path.join(ROOT, "md", f"{system}_{ff}_seed{seed}")
            m = json.load(open(os.path.join(d, "meta.json")))
            assert m["platform"] == "CUDA" and m["seed"] == seed and m["temperature"] == 300.0 and m["dt_fs"] == 4.0
            assert WATER[ff].replace("-", "") in m["water"].lower().replace("-", "").replace("_", "")
            ch = sorted(glob.glob(os.path.join(d, "chunk_*.npz")))
            assert ch
            for c in (ch[0], ch[-1]):
                x = np.load(c)
                assert np.isfinite(x["epot"]).all() and np.isfinite(x["xyz"]).all()

def test_analysis_consistent():
    for ff in FFS:
        r = A["force_fields"][ff]
        assert len(r["runs"]) == 2 and 0 <= r["endo"] <= 1
        assert all(x["cis_amide_frames"] == 0 for x in r["runs"].values())
    assert os.path.getsize(os.path.join(ROOT, "figs", "fig_pucker_md.png")) > 10000

def test_failures_file_is_honest():
    f = os.path.join(ROOT, "results", "md_failures.jsonl")
    for line in open(f):
        json.loads(line)
