#!/usr/bin/env python3
"""Study 4: which water contacts differ between the exo and endo pucker of Ace-Hyp-NMe?

For each pucker (PR xTB minima, points 0 and 1) one explicit water is placed at each hydrogen-bond site, plus a
five-water cluster with all sites filled. GFN2-xTB optimisation with psi=150, H-C-O-H=180 and chi2 fixed at the pucker
minimum (same restraints as the PR, so the pucker cannot change). B3LYP-D3BJ/def2-SVP DF-RKS (grid 3, conv 1e-9):
  E_int(CP) = E(AB) - E(A | AB basis) - E(B | AB basis)      counterpoise-corrected, D3(BJ) from real atoms only
  E_def     = E(A at cluster geometry) - E(A at its own minimum)
  E_bind    = E_int(CP) + E_def
These are gas-phase cluster electronic energies at 0 K, NOT solvation free energies. Resumable.
"""
import json, os, sys, time, traceback
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import qm_pr as qm
from pyscf import dft, gto, lib
from pyscf.dispersion import dftd3
H2K = 627.509474
N = ["CH3","H1","H2","H3","C0","O0","N","CA","HA","C","O","CB","HB2","HB3","CG","HG","CD","HD2","HD3","OD1","HD1","NN","HN","CN","HN1","HN2","HN3"]
src = json.load(open(os.path.join(ROOT, "inputs", "qm_geometries.json")))
SYM = src["symbols"]; T = {k: tuple(v) for k, v in src["torsion_atoms"].items()}
OUT = os.path.join(ROOT, "results", "microsolvation.jsonl")
threads = int(os.environ.get("OMP_NUM_THREADS", "6")); lib.num_threads(threads)

def unit(v): return v / np.linalg.norm(v)
def water_acceptor(x, h, heavy, d=1.9):
    """water O accepting the solute hydrogen h (bonded to heavy)"""
    u = unit(x[h] - x[heavy]); o = x[h] + d * u
    p = unit(np.cross(u, [0.3, 0.5, 0.8]))
    return [o, o + 0.96 * (np.cos(np.radians(52.3)) * u + np.sin(np.radians(52.3)) * p), o + 0.96 * (np.cos(np.radians(52.3)) * u - np.sin(np.radians(52.3)) * p)]
def water_donor(x, o, direction, d=1.9):
    """water donating a hydrogen to solute oxygen o along direction"""
    u = unit(direction); h1 = x[o] + d * u; ow = h1 + 0.96 * u
    p = unit(np.cross(u, [0.3, 0.5, 0.8])); h2 = ow + 0.96 * (np.cos(np.radians(75.5)) * u + np.sin(np.radians(75.5)) * p)
    return [ow, h1, h2]
i = N.index
SITES = {
    "OH_donates_to_water": lambda x: water_acceptor(x, i("HD1"), i("OD1")),
    "water_donates_to_OH": lambda x: water_donor(x, i("OD1"), -(unit(x[i("CG")] - x[i("OD1")]) + unit(x[i("HD1")] - x[i("OD1")]))),
    "water_donates_to_Hyp_C=O": lambda x: water_donor(x, i("O"), x[i("O")] - x[i("C")]),
    "water_donates_to_Ace_C=O": lambda x: water_donor(x, i("O0"), x[i("O0")] - x[i("C0")]),
    "NMe_NH_donates_to_water": lambda x: water_acceptor(x, i("HN"), i("NN")),
}
def energy(symbols, xyz, ghost=()):
    """DF-RKS B3LYP/def2-SVP SCF energy (no dispersion), ghost = indices carrying basis functions only"""
    atoms = [(("ghost-" + s) if k in ghost else s, tuple(p)) for k, (s, p) in enumerate(zip(symbols, xyz))]
    mol = gto.M(atom=atoms, basis="def2-svp", unit="Angstrom", verbose=0)
    mf = dft.RKS(mol, xc="b3lyp").density_fit(); mf.grids.level = 3; mf.conv_tol = 1e-9
    e = mf.kernel()
    if not mf.converged: raise RuntimeError("SCF not converged")
    return float(e)
def d3(symbols, xyz):
    mol = gto.M(atom=[(s, tuple(p)) for s, p in zip(symbols, xyz)], basis="def2-svp", unit="Angstrom", verbose=0)
    return float(dftd3.DFTD3Dispersion(mol, xc="b3lyp", version="d3bj").get_dispersion()["energy"])

done = {}
if os.path.exists(OUT):
    done = {(r["pucker"], r["site"]): r for r in map(json.loads, open(OUT))}
nA = len(SYM)
for pk, pidx in (("exo", 0), ("endo", 1)):
    xA0 = np.array(src["points"][pidx]["xyz"]); chi2 = src["points"][pidx]["chi2"]
    cons = [(T["psi"], 150.0), (T["oh"], 180.0), (T["chi2"], chi2)]
    if (pk, "none") not in done:
        r = dict(pucker=pk, site="none", e_solute_min=energy(SYM, xA0) + d3(SYM, xA0), chi2=chi2)
        open(OUT, "a").write(json.dumps(r) + "\n"); done[(pk, "none")] = r
    eA0 = done[(pk, "none")]["e_solute_min"]
    for site in list(SITES) + ["all_five"]:
        if (pk, site) in done: continue
        t = time.time()
        try:
            ws = [SITES[site](xA0)] if site != "all_five" else [f(xA0) for f in SITES.values()]
            sym = SYM + ["O", "H", "H"] * len(ws); x0 = np.vstack([xA0] + [np.array(w) for w in ws])
            x, e_xtb = qm.xtb_opt(sym, x0, cons)
            A, B = list(range(nA)), list(range(nA, len(sym)))
            sA, sB = [sym[k] for k in A], [sym[k] for k in B]
            eAB = energy(sym, x) + d3(sym, x)
            eA_cp = energy(sym, x, ghost=B) + d3(sA, x[A]); eB_cp = energy(sym, x, ghost=A) + d3(sB, x[B])
            eA = energy(sA, x[A]) + d3(sA, x[A])
            # contacts: every water-solute H...O/N distance below 2.5 A
            con = []
            for a in A:
                for b in B:
                    pair = {sym[a], sym[b]}
                    if "H" in pair and (pair & {"O", "N"}) and np.linalg.norm(x[a] - x[b]) < 2.5:
                        con.append([N[a], f"W{(b - nA)//3 + 1}:{sym[b]}", round(float(np.linalg.norm(x[a] - x[b])), 3)])
            r = dict(pucker=pk, site=site, n_water=len(ws), e_xtb=e_xtb, e_cluster=eAB, e_int_cp_kcal=(eAB - eA_cp - eB_cp) * H2K,
                     e_def_kcal=(eA - eA0) * H2K, bsse_solute_kcal=(eA - eA_cp) * H2K, contacts=con, symbols=sym, xyz=np.round(x, 6).tolist(),
                     wall_s=round(time.time() - t, 1), method="B3LYP-D3BJ/def2-SVP DF-RKS grid3, counterpoise")
            r["e_bind_kcal"] = r["e_int_cp_kcal"] + r["e_def_kcal"]
            with open(OUT, "a") as f: f.write(json.dumps(r) + "\n"); f.flush(); os.fsync(f.fileno())
            print(pk, site, f"Eint={r['e_int_cp_kcal']:.2f} Edef={r['e_def_kcal']:.2f}", con, r["wall_s"], flush=True)
        except Exception as exc:
            with open(os.path.join(ROOT, "results", "failures.jsonl"), "a") as f:
                f.write(json.dumps(dict(study="microsolvation", pucker=pk, site=site, error=repr(exc), traceback=traceback.format_exc())) + "\n")
            print("[FAIL]", pk, site, repr(exc), flush=True)
