#!/usr/bin/env python3
"""Resumable explicit-water MD of the (Pro-Hyp-Gly)4 triple helix, optionally with constant-velocity pulling.

Physics as run_md.py (PR settings). Additions, all recorded in meta.json:
 * axis restraint: 0.5*K_AX*((y1-y2)^2+(z1-z2)^2) between the CA centroids of the first and last triplet of all three
   chains (K_AX = 500 kJ/mol/nm^2). It keeps the helix along the long box axis so the 3.4 nm lateral box is safe; it
   acts only on two centroids' transverse separation and applies no force along the helix.
 * --pull RATE (nm/ns): adds 0.5*K_PULL*(|x1-x2| - L(t))^2 with L(t) = L0 + RATE*t, K_PULL = 1000 kJ/mol/nm^2, in a box
   lengthened to BOX_X_PULL. L0 is the mean end-to-end distance over the last half of a 1 ns unbiased-along-x equilibration.
Frames (solute only) every 1 ps; spring length/target saved with every frame.
usage: run_helix.py NS FF [FF ...] [--pull RATE] [--seed N] [--tag NAME]
"""
import argparse, glob, json, os, sys, time, traceback
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "src"))
import openmm, openmm.app as app, openmm.unit as u
from hypbench import ffreg, md
import extra_systems  # noqa: F401  registers helix4

K_AX, K_PULL, BOX_X_PULL, SAVE_PS, CHUNK_PS, EQUIL_PS = 500.0, 1000.0, 9.0, 1.0, 100.0, 1000.0

def end_groups(top):
    """CA indices of the first / last triplet of each chain (solute atoms come first in the solvated topology)"""
    g1, g2 = [], []
    for ch in list(top.chains())[:3]:
        cas = [a.index for a in ch.atoms() if a.name == "CA" and a.residue.name in ("PRO", "HYP", "GLY")]
        assert len(cas) == 12, len(cas)
        g1 += cas[:3]; g2 += cas[-3:]
    return g1, g2

def run(ff, ns, outdir, seed, pull):
    os.makedirs(outdir, exist_ok=True)
    if pull:
        fn, _ = md.SYSTEMS["helix4"]
        lat = md.prepare(ff, "helix4", seed)["box"][1]
        src = app.PDBFile(os.path.join(ffreg.ROOT, "structures", fn))
        tmp = os.path.join(outdir, "aligned.pdb")
        with open(tmp, "w") as fh:
            app.PDBFile.writeFile(src.topology, md.align_to_x(np.array(src.positions._value)) * 10 * u.angstrom, fh, keepIds=True)
        md.SYSTEMS["helix4_pull"] = (os.path.relpath(tmp, os.path.join(ffreg.ROOT, "structures")), (BOX_X_PULL, lat, lat))
        p = md.prepare(ff, "helix4_pull", seed)
    else:
        p = md.prepare(ff, "helix4", seed)
    # solute atoms are the first n_solute atoms in the PR topology for the Amber layout; CHARMM merges caps but keeps order
    g1, g2 = end_groups(p["topology"])
    f = openmm.CustomCentroidBondForce(2, "0.5*kax*((y1-y2)^2+(z1-z2)^2) + 0.5*kpull*(abs(x1-x2)-L)^2")
    f.addGlobalParameter("kax", K_AX); f.addGlobalParameter("kpull", 0.0); f.addGlobalParameter("L", 0.0)
    f.addGroup(g1); f.addGroup(g2); f.addBond([0, 1], []); f.setUsesPeriodicBoundaryConditions(False)
    p["system"].addForce(f)
    integ = openmm.LangevinMiddleIntegrator(md.TEMPERATURE * u.kelvin, 1.0 / u.picosecond, md.DT_FS * u.femtosecond)
    integ.setRandomNumberSeed(seed)
    sim = app.Simulation(p["topology"], p["system"], integ, openmm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
    n = p["n_solute"]; g1a, g2a = np.array(g1), np.array(g2)
    def solute():
        return sim.context.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(u.nanometer)[:n]
    def ee(x): return float(abs(x[g1a, 0].mean() - x[g2a, 0].mean()))
    state_file, meta_file = os.path.join(outdir, "state.xml"), os.path.join(outdir, "meta.json")
    chunks = sorted(glob.glob(os.path.join(outdir, "chunk_*.npz")))
    steps_frame = int(SAVE_PS * 1000 / md.DT_FS)
    if chunks and os.path.exists(state_file):
        sim.loadState(state_file); meta = json.load(open(meta_file))
    else:
        chunks = []
        sim.context.setPositions(p["positions"]); sim.minimizeEnergy(maxIterations=2000)
        sim.context.setVelocitiesToTemperature(md.TEMPERATURE * u.kelvin, seed)
        d = []
        for _ in range(int(EQUIL_PS / 10)):
            sim.step(int(10e3 / md.DT_FS)); d.append(ee(solute()))
        meta = dict(ff=ff, system="helix4", water=ffreg.FORCEFIELDS[ff]["water"], n_atoms=p["system"].getNumParticles(), n_solute=n,
                    box_nm=p["box"], dt_fs=md.DT_FS, hydrogen_mass=md.HMASS, temperature=md.TEMPERATURE, save_ps=SAVE_PS, equil_ps=EQUIL_PS,
                    k_axis=K_AX, k_pull=K_PULL if pull else 0.0, pull_rate_nm_per_ns=pull, L0_nm=float(np.mean(d[len(d)//2:])),
                    end_groups=[g1, g2], openmm=openmm.__version__, platform="CUDA mixed", seed=seed, charmm_lj_reencoding=p["lj_report"])
        json.dump(meta, open(meta_file, "w"), indent=1); sim.saveState(state_file)
    if pull: sim.context.setParameter("kpull", K_PULL)
    n_chunks = int(round(ns * 1000 / CHUNK_PS)); fpc = int(CHUNK_PS / SAVE_PS); t0, start = time.time(), len(chunks)
    for c in range(start, n_chunks):
        xyz = np.empty((fpc, n, 3), np.float32); L = np.empty(fpc); d = np.empty(fpc); epot = np.empty(fpc)
        for k in range(fpc):
            tps = (c * fpc + k + 1) * SAVE_PS
            if pull:
                # target advanced once per frame (1 ps): steps of RATE*1e-3 nm
                L[k] = meta["L0_nm"] + pull * tps / 1000; sim.context.setParameter("L", L[k])
            else: L[k] = np.nan
            sim.step(steps_frame)
            st = sim.context.getState(getPositions=True, getEnergy=True)
            xyz[k] = st.getPositions(asNumpy=True).value_in_unit(u.nanometer)[:n]; d[k] = ee(xyz[k])
            epot[k] = st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
        if not np.isfinite(epot).all(): raise RuntimeError(f"non-finite energy in chunk {c}")
        tmp = os.path.join(outdir, f"tmp_{c:04d}.npz")
        np.savez_compressed(tmp, xyz=xyz, epot=epot, L_target=L, end_to_end=d)
        os.replace(tmp, os.path.join(outdir, f"chunk_{c:04d}.npz")); sim.saveState(state_file)
        if (c + 1) % 10 == 0 or c + 1 == n_chunks:
            el = time.time() - t0
            print(f"{ff} {(c+1)*CHUNK_PS/1000:.1f}/{ns} ns  {(c+1-start)*CHUNK_PS/1000/el*86400:.0f} ns/day  d={d[-1]:.2f}", flush=True)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("ns", type=float); ap.add_argument("ffs", nargs="+")
    ap.add_argument("--pull", type=float, default=0.0); ap.add_argument("--seed", type=int, default=21); ap.add_argument("--tag", default=None)
    a = ap.parse_args()
    for ff in a.ffs:
        key = f"{a.tag or ('helix4_pull' if a.pull else 'helix4')}_{ff}_seed{a.seed}"
        try:
            run(ff, a.ns, os.path.join(ROOT, "md_helix", key), a.seed, a.pull)
        except Exception as exc:
            with open(os.path.join(ROOT, "results", "helix_failures.jsonl"), "a") as fh:
                fh.write(json.dumps(dict(run=key, error=repr(exc), traceback=traceback.format_exc())) + "\n")
            print("[FAIL]", key, repr(exc), flush=True)
    print("HELIX DONE", a.ffs, flush=True)
