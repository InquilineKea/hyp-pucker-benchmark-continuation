import hashlib, json, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = lambda n: [json.loads(l) for l in open(os.path.join(ROOT, "results", n)) if l.strip()]

def test_inputs_unchanged():
    h = lambda p: hashlib.sha256(open(os.path.join(ROOT, p), "rb").read()).hexdigest()
    assert h("inputs/qm_geometries.json") == "e1bf781611738b00373623768a2504886b3672e0effd813d94ec57ef2c7f1531"
    assert h("src/qm_pr.py") == "319bdb149bd71cbcf5af006a880600761b3dc4a57cdc47bc03e8a0965749d553"

def test_no_failures():
    assert R("failures.jsonl") == []

def test_analog_dft_complete_and_converged():
    recs = R("analog_dft.jsonl"); keys = set()
    for r in recs:
        assert r["converged"]
        k = (r["kind"], r["index"], r["method"]); assert k not in keys; keys.add(k)
    for mol in ("pro", "hyp4R", "hyp4S", "hyp3a", "hyp3b"):
        n = len(json.load(open(os.path.join(ROOT, "results", f"analog_geometries_{mol}.json")))["points"])
        assert sum(1 for k in keys if k[0] == mol) == 2 * n, mol

def test_regenerated_4R_control_matches_PR():
    c = json.load(open(os.path.join(ROOT, "results", "analog_analysis.json")))["control_vs_PR"]
    assert all(abs(v) < 0.05 for v in c.values())

def test_microsolvation_complete():
    recs = R("microsolvation.jsonl")
    assert len(recs) == 14 and {r["pucker"] for r in recs} == {"exo", "endo"}
    for r in recs:
        if r["site"] != "none":
            assert r["e_int_cp_kcal"] < 0 and r["e_def_kcal"] > -0.05 and r["contacts"]
