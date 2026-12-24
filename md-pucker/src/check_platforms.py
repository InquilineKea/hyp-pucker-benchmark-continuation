#!/usr/bin/env python3
"""CPU vs CUDA(mixed) potential energy of the identical initial solvated system, per force field."""
import json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import openmm, openmm.app as app, openmm.unit as u
from hypbench import md
out = {}
for ff in ("ff99SB", "ff14SB", "ff19SB", "C36m", "C36mGP"):
    p = md.prepare(ff, "dipeptide", 1)
    e = {}
    for plat, props in (("CPU", {}), ("CUDA", {"Precision": "mixed"})):
        sim = app.Simulation(p["topology"], p["system"], openmm.VerletIntegrator(0.001), openmm.Platform.getPlatformByName(plat), props)
        sim.context.setPositions(p["positions"])
        e[plat] = sim.context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
    out[ff] = dict(e, n_atoms=p["system"].getNumParticles(), rel_diff=abs(e["CPU"] - e["CUDA"]) / abs(e["CPU"]))
    print(ff, out[ff], flush=True)
json.dump(out, open(os.path.join(ROOT, "results", "platform_check.json"), "w"), indent=1)
