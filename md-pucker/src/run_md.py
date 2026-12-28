#!/usr/bin/env python3
"""Resumable explicit-water MD of Ace-Hyp-NMe for pucker populations.

System building and all MD settings are those of the PR's hypbench/md.py (prepare(), 300 K LangevinMiddle 1/ps,
4 fs with 3 amu hydrogens, MC barostat 1 bar, each force field's validated water, save every 0.2 ps).
Differences from hypbench.md.run: platform is selectable (CUDA mixed precision by default), chunks are 100 ps,
equilibration is 100 ps, and the seed is recorded per run.  Output chunk format is the same (md.load works).

usage: run_md.py SYSTEM NS FF [FF ...] [--platform CUDA|CPU] [--seed N] [--out DIR]
"""
import argparse
import glob
import json
import os
import sys
import time
import traceback

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import openmm  # noqa: E402
import openmm.app as app  # noqa: E402
import openmm.unit as u  # noqa: E402
from hypbench import ffreg, md  # noqa: E402
sys.path.insert(0, os.path.join(ROOT, "src"))
import extra_systems  # noqa: E402,F401  (Pro dipeptide systems)

CHUNK_PS, EQUIL_PS = 100.0, 100.0


def run(ff, system, ns, outdir, platform, seed):
    os.makedirs(outdir, exist_ok=True)
    p = md.prepare(ff, system, seed)
    integ = openmm.LangevinMiddleIntegrator(md.TEMPERATURE * u.kelvin, 1.0 / u.picosecond, md.DT_FS * u.femtosecond)
    integ.setRandomNumberSeed(seed)
    plat = openmm.Platform.getPlatformByName(platform)
    props = {"Precision": "mixed"} if platform == "CUDA" else {"Threads": str(os.cpu_count())}
    sim = app.Simulation(p["topology"], p["system"], integ, plat, props)
    state_file, meta_file = os.path.join(outdir, "state.xml"), os.path.join(outdir, "meta.json")
    chunks = sorted(glob.glob(os.path.join(outdir, "chunk_*.npz")))
    if chunks and os.path.exists(state_file):
        sim.loadState(state_file)
    else:
        chunks = []
        sim.context.setPositions(p["positions"])
        e0 = sim.context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
        sim.minimizeEnergy(maxIterations=1000)
        e1 = sim.context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
        sim.context.setVelocitiesToTemperature(md.TEMPERATURE * u.kelvin, seed)
        sim.step(int(EQUIL_PS * 1000 / md.DT_FS))
        json.dump(dict(ff=ff, system=system, water=ffreg.FORCEFIELDS[ff]["water"], n_atoms=p["system"].getNumParticles(),
                       n_solute=p["n_solute"], box_nm=p["box"], e_initial=e0, e_minimised=e1, dt_fs=md.DT_FS,
                       hydrogen_mass=md.HMASS, temperature=md.TEMPERATURE, charmm_lj_reencoding=p["lj_report"],
                       save_ps=md.SAVE_STEPS * md.DT_FS / 1000, equil_ps=EQUIL_PS, chunk_ps=CHUNK_PS,
                       nonbonded={k: str(v) for k, v in md.NB[ffreg.FORCEFIELDS[ff]["family"]].items()},
                       openmm=openmm.__version__, platform=platform, platform_properties=props, seed=seed),
                  open(meta_file, "w"), indent=1)
        sim.saveState(state_file)
    n_chunks = int(round(ns * 1000 / CHUNK_PS))
    fpc = int(CHUNK_PS * 1000 / md.DT_FS / md.SAVE_STEPS)
    n = p["n_solute"]
    t0, start = time.time(), len(chunks)
    for c in range(start, n_chunks):
        xyz, epot, vol, boxes = np.empty((fpc, n, 3), np.float32), np.empty(fpc), np.empty(fpc), np.empty((fpc, 3))
        for f in range(fpc):
            sim.step(md.SAVE_STEPS)
            st = sim.context.getState(getPositions=True, getEnergy=True)
            xyz[f] = st.getPositions(asNumpy=True).value_in_unit(u.nanometer)[:n]
            epot[f] = st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
            boxes[f] = np.diag(st.getPeriodicBoxVectors(asNumpy=True).value_in_unit(u.nanometer))
            vol[f] = np.prod(boxes[f])
        if not np.isfinite(epot).all():
            raise RuntimeError(f"non-finite potential energy in chunk {c}")
        tmp = os.path.join(outdir, f"tmp_{c:04d}.npz")
        np.savez_compressed(tmp, xyz=xyz, epot=epot, vol=vol, box=boxes)
        os.replace(tmp, os.path.join(outdir, f"chunk_{c:04d}.npz"))
        sim.saveState(state_file)
        if (c + 1) % 10 == 0 or c + 1 == n_chunks:
            el = time.time() - t0
            print(f"{ff} {system} {(c+1)*CHUNK_PS/1000:.1f}/{ns} ns  {(c+1-start)*CHUNK_PS/1000/el*86400:.0f} ns/day", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("system")
    ap.add_argument("ns", type=float)
    ap.add_argument("ffs", nargs="+")
    ap.add_argument("--platform", default="CUDA")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default=os.path.join(ROOT, "md"))
    a = ap.parse_args()
    for ff in a.ffs:
        key = f"{a.system}_{ff}_seed{a.seed}"
        try:
            run(ff, a.system, a.ns, os.path.join(a.out, key), a.platform, a.seed)
        except Exception as exc:
            with open(os.path.join(ROOT, "results", "md_failures.jsonl"), "a") as f:
                f.write(json.dumps(dict(run=key, ns=a.ns, error=repr(exc), traceback=traceback.format_exc())) + "\n")
            print("[FAIL]", key, repr(exc), flush=True)
    print("MD DONE", a.system, a.ffs, flush=True)
