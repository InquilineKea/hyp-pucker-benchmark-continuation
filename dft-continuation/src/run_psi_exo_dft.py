#!/usr/bin/env python3
"""Resumable gas-phase B3LYP-D3(BJ)/def2-SVP DF-RKS runner for Ace-Hyp-NMe psi_exo continuation.

Matches the exact DFT settings from PR #12 (acfbfe1d283481686c2b429f9cb16d7eea8ffce1):
  hypbench/qm.py:dft_sp + scripts/04_dft.py:METHODS["B3LYP-D3BJ/def2-SVP"]
  xc="b3lyp", basis="def2-svp", disp="d3bj", density_fit(), grids.level=3, conv_tol=1e-9.

All outputs, raw SCF logs, timings, versions, and failure states are written separately
from the original PR records in inputs/.
"""
import argparse
import datetime as dt
import importlib.metadata
import json
import os
import platform
import sys
import time
import traceback

HARTREE_KCAL = 627.509474
METHOD_NAME = "B3LYP-D3BJ/def2-SVP"
METHOD_KWARGS = dict(xc="b3lyp", basis="def2-svp", disp="d3bj", grid=3, conv_tol=1e-9, density_fit=True)
DEFAULT_CONTROL_INDEX = 16  # psi_exo +180


def get_versions():
    def pkg_ver(name):
        try:
            return importlib.metadata.version(name)
        except Exception:
            return None

    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "pyscf": pkg_ver("pyscf"),
        "pyscf_dispersion": pkg_ver("pyscf-dispersion"),
        "numpy": pkg_ver("numpy"),
        "scipy": pkg_ver("scipy"),
    }


def load_jsonl(path):
    if not os.path.exists(path):
        return []
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def append_jsonl(path, record):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())


def run_single_point(symbols, xyz_ang, raw_log_path, threads=4):
    """Run DF-RKS B3LYP-D3(BJ)/def2-SVP single point matching original hypbench/qm.py."""
    from pyscf import dft, gto, lib

    os.makedirs(os.path.dirname(raw_log_path), exist_ok=True)
    lib.num_threads(threads)

    t0 = time.perf_counter()
    mol = gto.M(
        atom=[(s, tuple(x)) for s, x in zip(symbols, xyz_ang)],
        basis=METHOD_KWARGS["basis"],
        unit="Angstrom",
        verbose=4,
        output=raw_log_path,
    )
    mf = dft.RKS(mol, xc=METHOD_KWARGS["xc"]).density_fit()
    mf.grids.level = METHOD_KWARGS["grid"]
    mf.conv_tol = METHOD_KWARGS["conv_tol"]
    mf.disp = METHOD_KWARGS["disp"]
    e_tot = float(mf.kernel())
    elapsed = round(time.perf_counter() - t0, 3)

    e_disp = float(mf.scf_summary.get("dispersion", float("nan")))
    converged = bool(mf.converged)
    nbas = int(mol.nao)
    cycles = int(getattr(mf, "cycles", -1))
    # Close log handle cleanly so file is completely flushed
    if hasattr(mol, "stdout") and mol.stdout is not sys.stdout:
        try:
            mol.stdout.flush()
            mol.stdout.close()
        except Exception:
            pass

    return {
        "e_tot": e_tot,
        "e_disp": e_disp,
        "e_no_disp": e_tot - e_disp if e_disp == e_disp else None,
        "converged": converged,
        "nbas": nbas,
        "scf_cycles": cycles,
        "seconds": elapsed,
    }


def main():
    ap = argparse.ArgumentParser(description="Resumable psi_exo DFT single-point runner")
    ap.add_argument("--root", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    help="Workspace root containing inputs/ and results/")
    ap.add_argument("--mode", choices=["control", "missing", "custom"], required=True)
    ap.add_argument("--indices", type=int, nargs="*", default=None, help="Explicit point indices (for --mode custom or control)")
    ap.add_argument("--threads", type=int, default=max(1, os.cpu_count() or 1))
    ap.add_argument("--max-jobs", type=int, default=100)
    ap.add_argument("--force", action="store_true", help="Re-run even if already present in output JSONL")
    args = ap.parse_args()

    inputs_dir = os.path.join(args.root, "inputs")
    results_dir = os.path.join(args.root, "results")
    logs_dir = os.path.join(results_dir, "logs")
    os.makedirs(logs_dir, exist_ok=True)

    G = json.load(open(os.path.join(inputs_dir, "qm_geometries.json"), "r", encoding="utf-8"))
    planned = json.load(open(os.path.join(inputs_dir, "dft_planned_jobs.json"), "r", encoding="utf-8"))
    orig_dft = load_jsonl(os.path.join(inputs_dir, "dft_energies.jsonl"))
    orig_map = {(r["index"], r["method"]): r for r in orig_dft}

    if args.mode == "control":
        target_indices = args.indices if args.indices else [DEFAULT_CONTROL_INDEX]
        out_path = os.path.join(results_dir, "control_reproduction.jsonl")
        role = "control"
    elif args.mode == "missing":
        target_indices = [
            j["index"] for j in planned
            if j["scan"] == "psi_exo" and j["method"] == METHOD_NAME and (j["index"], j["method"]) not in orig_map
        ]
        out_path = os.path.join(results_dir, "psi_exo_new_dft.jsonl")
        role = "missing_psi_exo"
    else:
        if not args.indices:
            ap.error("--mode custom requires --indices")
        target_indices = args.indices
        out_path = os.path.join(results_dir, "psi_exo_new_dft.jsonl")
        role = "custom"

    fail_path = os.path.join(results_dir, "failures.jsonl")
    done_rows = load_jsonl(out_path)
    done_ok = {(r["index"], r["method"]) for r in done_rows if r.get("status") == "ok" and r.get("converged")}

    versions = get_versions()
    ran = 0
    for idx in target_indices:
        if ran >= args.max_jobs:
            break
        if not args.force and (idx, METHOD_NAME) in done_ok:
            print(f"[SKIP] index={idx} already converged in {out_path}", flush=True)
            continue
        pt = G["points"][idx]
        label = pt["label"]
        safe_label = label.replace("+", "p").replace("-", "m")
        raw_log_rel = os.path.join("results", "logs", f"{role}_idx{idx:02d}_{pt['scan']}_{safe_label}.scf.log")
        raw_log_abs = os.path.join(args.root, raw_log_rel)

        print(f"[RUN] role={role} index={idx} scan={pt['scan']} label={label} threads={args.threads} ...", flush=True)
        ts = dt.datetime.now(dt.timezone.utc).isoformat()
        base_rec = {
            "index": idx,
            "scan": pt["scan"],
            "label": label,
            "psi_constraint": pt["constraints"].get("psi"),
            "chi2_constraint": pt["constraints"].get("chi2"),
            "oh_constraint": pt["constraints"].get("oh"),
            "method": METHOD_NAME,
            "method_settings": METHOD_KWARGS,
            "role": role,
            "threads": args.threads,
            "versions": versions,
            "raw_log": raw_log_rel,
            "timestamp_utc": ts,
        }
        try:
            res = run_single_point(G["symbols"], pt["xyz"], raw_log_abs, threads=args.threads)
            rec = {**base_rec, **res, "status": "ok" if res["converged"] else "not_converged"}
            if (idx, METHOD_NAME) in orig_map:
                orig = orig_map[(idx, METHOD_NAME)]
                rec["original_e_tot"] = orig["e_tot"]
                rec["original_e_disp"] = orig["e_disp"]
                rec["original_seconds"] = orig["seconds"]
                rec["delta_e_tot_hartree"] = res["e_tot"] - orig["e_tot"]
                rec["delta_e_tot_kcal"] = (res["e_tot"] - orig["e_tot"]) * HARTREE_KCAL
                rec["delta_e_disp_hartree"] = res["e_disp"] - orig["e_disp"]
            append_jsonl(out_path, rec)
            if not res["converged"]:
                append_jsonl(fail_path, {**rec, "error": "SCF did not converge"})
            print(
                f"[DONE] idx={idx} {pt['scan']} {label:>4s} e_tot={res['e_tot']:.10f} "
                f"e_disp={res['e_disp']:.10f} conv={res['converged']} nbas={res['nbas']} "
                f"t={res['seconds']:.2f}s"
                + (f" delta={rec['delta_e_tot_kcal']:+.6e} kcal/mol" if "delta_e_tot_kcal" in rec else ""),
                flush=True,
            )
        except Exception as exc:
            err_rec = {
                **base_rec,
                "status": "error",
                "converged": False,
                "error": repr(exc),
                "traceback": traceback.format_exc(),
            }
            append_jsonl(fail_path, err_rec)
            print(f"[FAIL] idx={idx} {pt['scan']} {label}: {exc}", flush=True)
            raise
        ran += 1

    remaining = [
        idx for idx in target_indices
        if (idx, METHOD_NAME) not in {(r["index"], r["method"]) for r in load_jsonl(out_path) if r.get("status") == "ok" and r.get("converged")}
    ]
    print(f"[SUMMARY] mode={args.mode} ran={ran} remaining_indices={remaining}", flush=True)


if __name__ == "__main__":
    main()
