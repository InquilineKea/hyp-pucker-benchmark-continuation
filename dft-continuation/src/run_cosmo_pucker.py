#!/usr/bin/env python3
"""Resumable B3LYP-D3(BJ)/def2-SVP/ddCOSMO(water, eps=78.3553) single points on the 13 gas-phase GFN2-xTB pucker-scan
geometries (indices 2-14), plus a control re-run of index 0 against the original PR record.

Not a planned job of PR #12: this extends the PR's existing ddCOSMO method (hypbench/qm.py:dft_sp with solvent_eps)
to the pucker scan. Output: results/cosmo_pucker_dft.jsonl, results/cosmo_control.jsonl, logs in results/logs/cosmo_*.
"""
import argparse
import datetime as dt
import json
import os
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_psi_exo_dft import append_jsonl, get_versions, load_jsonl  # noqa: E402

METHOD = "B3LYP-D3BJ/def2-SVP/ddCOSMO(water)"
SETTINGS = dict(xc="b3lyp", basis="def2-svp", disp="d3bj", grid=3, conv_tol=1e-9, density_fit=True, solvent="ddCOSMO", solvent_eps=78.3553)


def single_point(symbols, xyz, log, threads):
    from pyscf import dft, gto, lib

    lib.num_threads(threads)
    t0 = time.perf_counter()
    mol = gto.M(atom=[(s, tuple(x)) for s, x in zip(symbols, xyz)], basis="def2-svp", unit="Angstrom", verbose=4, output=log)
    mf = dft.RKS(mol, xc="b3lyp").density_fit()
    mf = mf.ddCOSMO()
    mf.with_solvent.eps = SETTINGS["solvent_eps"]
    mf.grids.level = 3
    mf.conv_tol = 1e-9
    mf.disp = "d3bj"
    e = float(mf.kernel())
    out = dict(e_tot=e, e_disp=float(mf.scf_summary.get("dispersion", float("nan"))), e_solvent=float(mf.scf_summary.get("e_solvent", float("nan"))),
               converged=bool(mf.converged), nbas=int(mol.nao), scf_cycles=int(getattr(mf, "cycles", -1)), seconds=round(time.perf_counter() - t0, 3))
    mol.stdout.flush()
    mol.stdout.close()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 1)
    a = ap.parse_args()
    inp, res = os.path.join(a.root, "inputs"), os.path.join(a.root, "results")
    G = json.load(open(os.path.join(inp, "qm_geometries.json")))
    orig = {r["index"]: r for r in load_jsonl(os.path.join(inp, "dft_energies.jsonl")) if r["method"] == METHOD}
    jobs = [("control", 0, os.path.join(res, "cosmo_control.jsonl"))] + [
        ("pucker", i, os.path.join(res, "cosmo_pucker_dft.jsonl")) for i, p in enumerate(G["points"]) if p["scan"] == "pucker"]
    versions = get_versions()
    for role, i, out in jobs:
        if i in {r["index"] for r in load_jsonl(out) if r.get("converged")}:
            continue
        pt = G["points"][i]
        lab = pt["label"].replace("+", "p").replace("-", "m")
        rel = os.path.join("results", "logs", f"cosmo_{role}_idx{i:02d}_{pt['scan']}_{lab}.scf.log")
        base = dict(index=i, scan=pt["scan"], label=pt["label"], constraints=pt["constraints"], method=METHOD, method_settings=SETTINGS,
                    role=role, threads=a.threads, versions=versions, raw_log=rel, timestamp_utc=dt.datetime.now(dt.timezone.utc).isoformat())
        try:
            r = single_point(G["symbols"], pt["xyz"], os.path.join(a.root, rel), a.threads)
            rec = dict(base, **r, status="ok" if r["converged"] else "not_converged")
            if role == "control":
                rec["original_e_tot"] = orig[i]["e_tot"]
                rec["delta_kcal"] = (r["e_tot"] - orig[i]["e_tot"]) * 627.509474
            append_jsonl(out, rec)
            if not r["converged"]:
                append_jsonl(os.path.join(res, "failures.jsonl"), dict(rec, error="SCF did not converge"))
            print(f"[DONE] {role} idx={i} {pt['label']} e={r['e_tot']:.10f} conv={r['converged']} t={r['seconds']}s" + (f" dE_vs_orig={rec['delta_kcal']:.2e} kcal/mol" if role == "control" else ""), flush=True)
        except Exception as exc:
            append_jsonl(os.path.join(res, "failures.jsonl"), dict(base, status="error", converged=False, error=repr(exc), traceback=traceback.format_exc()))
            print(f"[FAIL] idx={i}: {exc!r}", flush=True)
    done = {r["index"] for r in load_jsonl(os.path.join(res, "cosmo_pucker_dft.jsonl")) if r.get("converged")}
    print("[SUMMARY] remaining pucker indices:", [i for _, i, _ in jobs[1:] if i not in done], flush=True)


if __name__ == "__main__":
    main()
