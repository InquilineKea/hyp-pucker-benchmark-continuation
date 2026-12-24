#!/usr/bin/env python3
"""Resumable runner for every planned DFT job of PR #12 that has no record yet.

Settings per method are those of scripts/04_dft.py + hypbench/qm.py:dft_sp
(DF-RKS, conv_tol=1e-9, grid level 3 unless stated). Output: results/remaining_dft.jsonl,
raw SCF logs in results/logs/, failures in results/failures.jsonl. A failed job does not stop the queue.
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

METHODS = {
    "B3LYP-D3BJ/def2-SVP": dict(xc="b3lyp", basis="def2-svp", disp="d3bj", grid=3),
    "M06-2X/def2-SVP": dict(xc="m062x", basis="def2-svp", disp=None, grid=4),
}


def single_point(symbols, xyz, log, threads, xc, basis, disp, grid):
    from pyscf import dft, gto, lib

    lib.num_threads(threads)
    t0 = time.perf_counter()
    mol = gto.M(atom=[(s, tuple(x)) for s, x in zip(symbols, xyz)], basis=basis, unit="Angstrom", verbose=4, output=log)
    mf = dft.RKS(mol, xc=xc).density_fit()
    mf.grids.level = grid
    mf.conv_tol = 1e-9
    if disp:
        mf.disp = disp
    e = float(mf.kernel())
    out = dict(e_tot=e, e_disp=float(mf.scf_summary.get("dispersion", float("nan"))) if disp else None,
               converged=bool(mf.converged), nbas=int(mol.nao), scf_cycles=int(getattr(mf, "cycles", -1)),
               seconds=round(time.perf_counter() - t0, 3))
    mol.stdout.flush()
    mol.stdout.close()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--max-jobs", type=int, default=10**6)
    a = ap.parse_args()
    inp, res = os.path.join(a.root, "inputs"), os.path.join(a.root, "results")
    G = json.load(open(os.path.join(inp, "qm_geometries.json")))
    planned = json.load(open(os.path.join(inp, "dft_planned_jobs.json")))
    out = os.path.join(res, "remaining_dft.jsonl")
    ok = lambda rows: {(r["index"], r["method"]) for r in rows if r.get("converged")}
    have = ok(load_jsonl(os.path.join(inp, "dft_energies.jsonl"))) | ok(load_jsonl(os.path.join(res, "psi_exo_new_dft.jsonl")))
    todo = [j for j in planned if (j["index"], j["method"]) not in have]
    versions, ran = get_versions(), 0
    for j in todo:
        key = (j["index"], j["method"])
        if key in ok(load_jsonl(out)):
            continue
        if ran >= a.max_jobs:
            break
        if j["method"] not in METHODS:
            append_jsonl(os.path.join(res, "failures.jsonl"), dict(j, status="error", error="method not configured"))
            continue
        pt = G["points"][j["index"]]
        tag = j["method"].split("/")[0].replace("-", "").lower()
        lab = pt["label"].replace("+", "p").replace("-", "m")
        rel = os.path.join("results", "logs", f"remaining_{tag}_idx{j['index']:02d}_{pt['scan']}_{lab}.scf.log")
        base = dict(index=j["index"], scan=pt["scan"], label=pt["label"], constraints=pt["constraints"], method=j["method"],
                    method_settings=dict(METHODS[j["method"]], conv_tol=1e-9, density_fit=True), role="remaining",
                    threads=a.threads, versions=versions, raw_log=rel, timestamp_utc=dt.datetime.now(dt.timezone.utc).isoformat())
        try:
            r = single_point(G["symbols"], pt["xyz"], os.path.join(a.root, rel), a.threads, **METHODS[j["method"]])
            rec = dict(base, **r, status="ok" if r["converged"] else "not_converged")
            append_jsonl(out, rec)
            if not r["converged"]:
                append_jsonl(os.path.join(res, "failures.jsonl"), dict(rec, error="SCF did not converge"))
            print(f"[DONE] {j['method']} idx={j['index']} {pt['scan']} {pt['label']} e={r['e_tot']:.10f} conv={r['converged']} t={r['seconds']}s", flush=True)
        except Exception as exc:
            append_jsonl(os.path.join(res, "failures.jsonl"), dict(base, status="error", converged=False, error=repr(exc), traceback=traceback.format_exc()))
            print(f"[FAIL] {j['method']} idx={j['index']}: {exc!r}", flush=True)
        ran += 1
    left = [(j["index"], j["scan"], j["label"], j["method"]) for j in todo if (j["index"], j["method"]) not in ok(load_jsonl(out))]
    print(f"[SUMMARY] ran={ran} remaining={left}", flush=True)


if __name__ == "__main__":
    main()
