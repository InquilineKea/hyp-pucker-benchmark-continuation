#!/usr/bin/env python3
"""Umbrella sampling along chi2 (CA-CB-CG-CD) of Ace-Hyp-NMe in explicit water. Same physics as run_md.py.

Harmonic bias 0.5*K*d^2 (d = periodic chi2 - chi2_0), K = 200 kJ/mol/rad^2, windows -52.5..+52.5 deg step 7.5.
Per window: 100 ps equilibration + NS ns production, chi2 saved every 0.2 ps. Resumable (skips finished windows).
usage: run_umbrella.py NS FF [FF ...] [--seed N] [--system dipeptide|pro_dipeptide] [--out DIR] [--k K] [--centers ...]
"""
import argparse, json, os, sys, time, traceback
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import openmm, openmm.app as app, openmm.unit as u
sys.path.insert(0, os.path.join(ROOT, "src"))
from hypbench import ffreg, md, geom
import extra_systems  # noqa: F401

K = 200.0
CENTERS = [round(-52.5 + 7.5 * i, 1) for i in range(15)]

def run(ff, ns, seed, system="dipeptide", outroot="md_umbrella", K=K, centers=CENTERS):
    out = os.path.join(ROOT, outroot, ff)
    os.makedirs(out, exist_ok=True)
    p = md.prepare(ff, system, seed)
    res = [r for r in p["topology"].residues() if r.name in ("HYP", "PRO")][0]
    at = {a.name: a.index for a in res.atoms()}
    idx = [at[n] for n in ("CA", "CB", "CG", "CD")]
    f = openmm.CustomTorsionForce("0.5*k*d^2; d=min(dd, 2*pi-dd); dd=abs(theta-theta0); pi=3.141592653589793")
    f.addGlobalParameter("k", K); f.addGlobalParameter("theta0", 0.0)
    f.addTorsion(*idx, [])
    p["system"].addForce(f)
    integ = openmm.LangevinMiddleIntegrator(md.TEMPERATURE * u.kelvin, 1.0 / u.picosecond, md.DT_FS * u.femtosecond)
    integ.setRandomNumberSeed(seed)
    sim = app.Simulation(p["topology"], p["system"], integ, openmm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
    sim.context.setPositions(p["positions"])
    sim.minimizeEnergy(maxIterations=1000)
    sim.context.setVelocitiesToTemperature(md.TEMPERATURE * u.kelvin, seed)
    nfr = int(ns * 1e6 / md.DT_FS / md.SAVE_STEPS)
    # walk from the exo start (+30) outward: +30 -> +52.5, then down to -52.5
    order = sorted(centers, key=lambda c: (c < 30, abs(c - 30) if c >= 30 else -c))
    t0 = time.time()
    for c in order:
        fn = os.path.join(out, f"win_{c:+06.1f}.npz")
        sim.context.setParameter("theta0", np.radians(c))
        sim.step(int(100e3 / md.DT_FS))
        if os.path.exists(fn):
            continue
        chi = np.empty(nfr, np.float32)
        for i in range(nfr):
            sim.step(md.SAVE_STEPS)
            x = sim.context.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(u.nanometer)
            chi[i] = geom.dihedral(*[x[j] for j in idx])
        np.savez_compressed(fn, chi2=chi, center=c, k_kj_mol_rad2=K, save_ps=md.SAVE_STEPS * md.DT_FS / 1000, ff=ff, seed=seed,
                            water=ffreg.FORCEFIELDS[ff]["water"], openmm=openmm.__version__)
        print(f"{ff} window {c:+.1f} mean {chi.mean():+.1f} sd {chi.std():.1f}  {time.time()-t0:.0f}s", flush=True)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("ns", type=float); ap.add_argument("ffs", nargs="+"); ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--system", default="dipeptide"); ap.add_argument("--out", default="md_umbrella")
    ap.add_argument("--k", type=float, default=K); ap.add_argument("--centers", type=float, nargs="*", default=CENTERS)
    a = ap.parse_args()
    for ff in a.ffs:
        try:
            run(ff, a.ns, a.seed, a.system, a.out, a.k, a.centers)
        except Exception as exc:
            with open(os.path.join(ROOT, "results", "umbrella_failures.jsonl"), "a") as fh:
                fh.write(json.dumps(dict(ff=ff, error=repr(exc), traceback=traceback.format_exc())) + "\n")
            print("[FAIL]", ff, repr(exc), flush=True)
    print("UMBRELLA DONE", a.ffs, flush=True)
