#!/usr/bin/env python3
"""GFN2-xTB geometries for Ace-X-NMe, X = Pro, 4R-Hyp (control), 4S-Hyp, and the two 3-Hyp epimers.

Same protocol as the PR's scripts/03_qm_geometries.py (psi fixed 150, H-C-O-H fixed 180, minima + 13-point chi2 scan
in both directions keeping the lower energy, OH rotamers +-60 at the minima). Analogs are built from the PR's exo
minimum by swapping substituents; xTB then relaxes them. Output: results/analog_geometries.json
"""
import json, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import qm_pr as qm

NAMES = ["CH3","H1","H2","H3","C0","O0","N","CA","HA","C","O","CB","HB2","HB3","CG","HG","CD","HD2","HD3","OD1","HD1",
         "NN","HN","CN","HN1","HN2","HN3"]
src = json.load(open(os.path.join(ROOT, "inputs", "qm_geometries.json")))
X0 = np.array(src["points"][0]["xyz"]); SYM0 = src["symbols"]
assert len(NAMES) == len(SYM0) and src["torsion_atoms"]["chi2"] == [NAMES.index(n) for n in ("CA","CB","CG","CD")]

def dih(x, i, j, k, l):
    b0, b1, b2 = x[i]-x[j], x[k]-x[j], x[l]-x[k]
    b1 = b1/np.linalg.norm(b1); v = b0-np.dot(b0,b1)*b1; w = b2-np.dot(b2,b1)*b1
    return float(np.degrees(np.arctan2(np.dot(np.cross(b1,v),w), np.dot(v,w))))
assert abs(dih(X0, *src["torsion_atoms"]["chi2"]) - src["points"][0]["chi2"]) < 1e-3

def build(kind):
    """returns names, symbols, xyz, oh torsion names (or None)"""
    x = {n: X0[i].copy() for i, n in enumerate(NAMES)}; sym = dict(zip(NAMES, SYM0))
    def along(c, to, d): v = x[to]-x[c]; return x[c] + v/np.linalg.norm(v)*d
    if kind == "hyp4R": return NAMES, SYM0, X0.copy(), ("HG","CG","OD1","HD1")
    carbon, hgem, hrep = dict(pro=("CG","HG",None), hyp4S=("CG","OD1","HG"), hyp3a=("CB","HB3","HB2"), hyp3b=("CB","HB2","HB3"))[kind]
    # old hydroxyl oxygen becomes H
    x["OD1"] = along("CG", "OD1", 1.09); sym["OD1"] = "H"
    names = [n for n in NAMES if n != "HD1"]
    if kind == "pro":
        return names, [sym[n] for n in names], np.array([x[n] for n in names]), None
    x[hrep] = along(carbon, hrep, 1.43); sym[hrep] = "O"
    # hydroxyl H anti to the geminal H (which is "OD1" for 4S)
    g = "OD1" if kind == "hyp4S" else hgem
    u = x[hrep]-x[carbon]; u /= np.linalg.norm(u); a = x[carbon]-x[g]; a -= np.dot(a,u)*u; a /= np.linalg.norm(a)
    x["HD1"] = x[hrep] + 0.97*(np.cos(np.radians(70.5))*u + np.sin(np.radians(70.5))*a)
    return NAMES, [sym[n] for n in NAMES], np.array([x[n] for n in NAMES]), (g, carbon, hrep, "HD1")

def face(names, x, onm):
    """'trans' if the hydroxyl O and the carboxyl C lie on opposite faces of the ring mean plane"""
    ring = np.array([x[names.index(n)] for n in ("N","CA","CB","CG","CD")]); c = ring.mean(0)
    nrm = np.linalg.svd(ring-c)[2][2]
    return "cis" if np.dot(x[names.index(onm)]-c, nrm)*np.dot(x[names.index("C")]-c, nrm) > 0 else "trans"

out = {}
for kind in sys.argv[1:] or ["hyp4R", "pro", "hyp4S", "hyp3a", "hyp3b"]:
    names, sym, x0, oh = build(kind)
    ix = lambda *ns: tuple(names.index(n) for n in ns)
    T = dict(phi=ix("C0","N","CA","C"), psi=ix("N","CA","C","NN"), chi2=ix("CA","CB","CG","CD"))
    if oh: T["oh"] = ix(*oh)
    base = dict(psi=150.0, **({"oh": 180.0} if oh else {}))
    pts = []
    def opt(x, **cons):
        return qm.xtb_opt(sym, x, [(T[k], v) for k, v in cons.items()])
    def add(scan, label, x, e, cons, **extra):
        m = {k: dih(x, *T[k]) for k in T}
        pts.append(dict(scan=scan, label=label, xyz=np.round(x, 6).tolist(), e_xtb=e, constraints=cons, **m, **extra))
        print(f"{kind:6s} {scan:10s} {label:>6s} E={e:.6f} " + " ".join(f"{k}={v:7.1f}" for k, v in m.items()), flush=True)
    xe, ee = opt(x0, **base, chi2=30.0); xe, ee = opt(xe, **base); add("minimum", "exo", xe, ee, base)
    xn, en = opt(xe, **base, chi2=-35.0); xn, en = opt(xn, **base); add("minimum", "endo", xn, en, base)
    grid = np.arange(-45.0, 45.01, 7.5); best = {}
    for start, order in ((xe, grid[::-1]), (xn, grid)):
        x = start
        for c2 in order:
            x, e = opt(x, **base, chi2=float(c2))
            if c2 not in best: best[c2] = (x, e, 0.0)
            else: best[c2] = (x, e, abs(e-best[c2][1])) if e < best[c2][1] else (best[c2][0], best[c2][1], abs(e-best[c2][1]))
    for c2 in grid:
        add("pucker", f"{c2:+.1f}", best[c2][0], best[c2][1], dict(base, chi2=float(c2)), hysteresis_hartree=best[c2][2])
    if oh:
        for pk, xs in (("exo", xe), ("endo", xn)):
            for ohv in (60.0, -60.0):
                x, e = opt(xs, psi=150.0, oh=ohv); add(f"ohrot_{pk}", f"{ohv:+.0f}", x, e, dict(psi=150.0, oh=ohv))
    out[kind] = dict(names=names, symbols=sym, torsion_atoms={k: list(v) for k, v in T.items()}, points=pts,
                     oh_face=face(names, xe, oh[2]) if oh else None, oh_carbon=oh[1] if oh else None)
    json.dump(out[kind], open(os.path.join(ROOT, "results", f"analog_geometries_{kind}.json"), "w"))
    print(kind, "OH face:", out[kind]["oh_face"], flush=True)
