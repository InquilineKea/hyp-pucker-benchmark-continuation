#!/usr/bin/env python3
"""Resumable DFT single points on results/analog_geometries_<kind>.json (PR settings: DF-RKS B3LYP-D3BJ/def2-SVP, grid 3,
conv 1e-9; gas and ddCOSMO eps=78.3553). Appends to results/analog_dft.jsonl; failures to results/failures.jsonl."""
import json, os, sys, time, traceback
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import qm_pr as qm, pyscf
METHODS = {"B3LYP-D3BJ/def2-SVP": {}, "B3LYP-D3BJ/def2-SVP/ddCOSMO(water)": dict(solvent_eps=78.3553)}
OUT = os.path.join(ROOT, "results", "analog_dft.jsonl")
done = set()
if os.path.exists(OUT):
    done = {(r["kind"], r["index"], r["method"]) for r in map(json.loads, open(OUT))}
threads = int(os.environ.get("OMP_NUM_THREADS", "6"))
for kind in sys.argv[1:]:
    g = json.load(open(os.path.join(ROOT, "results", f"analog_geometries_{kind}.json")))
    for m, kw in METHODS.items():
        for i, p in enumerate(g["points"]):
            if (kind, i, m) in done: continue
            t = time.time()
            try:
                r = qm.dft_sp(g["symbols"], p["xyz"], xc="b3lyp", basis="def2-svp", disp="d3bj", threads=threads, grid=3, **kw)
                if not r["converged"]: raise RuntimeError("SCF not converged")
                rec = dict(kind=kind, index=i, scan=p["scan"], label=p["label"], method=m, chi2=p["chi2"], **r,
                           wall_s=round(time.time() - t, 1), threads=threads, pyscf=pyscf.__version__)
                with open(OUT, "a") as f: f.write(json.dumps(rec) + "\n"); f.flush(); os.fsync(f.fileno())
                print(kind, i, p["scan"], p["label"], m.split("/")[-1], f"{r['e_tot']:.8f}", rec["wall_s"], flush=True)
            except Exception as exc:
                with open(os.path.join(ROOT, "results", "failures.jsonl"), "a") as f:
                    f.write(json.dumps(dict(kind=kind, index=i, method=m, error=repr(exc), traceback=traceback.format_exc())) + "\n")
                print("[FAIL]", kind, i, m, repr(exc), flush=True)
