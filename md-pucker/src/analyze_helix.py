#!/usr/bin/env python3
"""Studies 5 and 7: ring pucker of every Pro/Hyp in the (POG)4 triple helix, at rest and under pulling.

Writes results/helix_analysis.json, figs/fig_helix_pucker.png, figs/fig_helix_pull.png.
endo = chi2 < 0. 'interior' = triplets 2-3 of each chain (6 Pro + 6 Hyp); terminal triplets are reported separately.
Helix integrity = number of interchain Gly N ... O=C Pro(X) contacts < 0.35 nm (9 possible in the crystal segment is
measured from frame 0, not assumed). First 2 ns of each equilibrium run are discarded.
"""
import glob, json, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import openmm.app as app
from hypbench import build
FFS = ["ff99SB", "ff14SB", "ff19SB", "C36m", "C36mGP"]
KT = 0.0019872041 * 300
top = app.PDBFile(os.path.join(ROOT, "structures", "pog4_triple_helix.pdb")).topology
rows = [r for r in build.residue_table(top) if r["resname"] in ("PRO", "HYP")]
chains = list(top.chains())
def triplet(row):
    res = [r for r in next(c for c in chains if c.id == row["chain"]).residues() if r.name in ("PRO", "HYP", "GLY")]
    return [r.id for r in res].index(row["resid"]) // 3
TRI = np.array([triplet(r) for r in rows]); NAME = np.array([r["resname"] for r in rows]); INT = (TRI == 1) | (TRI == 2)
glyN = [(a.index, a.residue.chain.id) for a in top.atoms() if a.name == "N" and a.residue.name == "GLY"]
proO = [(a.index, a.residue.chain.id) for a in top.atoms() if a.name == "O" and a.residue.name == "PRO"]
PAIRS = np.array([(i, j) for i, ci in glyN for j, cj in proO if ci != cj])

def load(d):
    fs = sorted(glob.glob(os.path.join(d, "chunk_*.npz")))
    if not fs: return None
    z = [np.load(f) for f in fs]
    xyz = np.concatenate([a["xyz"] for a in z])
    m = build.measure(rows, xyz)
    hb = (np.linalg.norm(xyz[:, PAIRS[:, 0]] - xyz[:, PAIRS[:, 1]], axis=-1) < 0.35).sum(1)
    return dict(chi2=np.stack([x["chi2"] for x in m], 1), phi=np.stack([x["phi"] for x in m], 1), psi=np.stack([x["psi"] for x in m], 1),
                hb=hb, d=np.concatenate([a["end_to_end"] for a in z]), L=np.concatenate([a["L_target"] for a in z]),
                meta=json.load(open(os.path.join(d, "meta.json"))))

def block_se(x, nb=5):
    return float(np.std([b.mean() for b in np.array_split(x, nb)]) / np.sqrt(nb))

out = dict(equilibrium={}, pulling={}); eq = {}; pl = {}
for ff in FFS:
    r = load(glob.glob(os.path.join(ROOT, "md_helix", f"helix4_{ff}_seed*"))[0]) if glob.glob(os.path.join(ROOT, "md_helix", f"helix4_{ff}_seed*")) else None
    if r:
        n0 = int(2000 / r["meta"]["save_ps"]); endo = r["chi2"][n0:] < 0; o = dict(ns_analysed=float(len(endo) * r["meta"]["save_ps"] / 1000))
        for nm in ("HYP", "PRO"):
            for lab, sel in (("interior", INT), ("terminal", ~INT)):
                s = (NAME == nm) & sel; f = endo[:, s].mean(1)
                o[f"{nm}_{lab}_endo"] = float(f.mean()); o[f"{nm}_{lab}_endo_se"] = block_se(f)
                o[f"{nm}_{lab}_transitions_per_residue_per_ns"] = float(np.abs(np.diff(endo[:, s].astype(int), axis=0)).sum() / s.sum() / o["ns_analysed"])
                o[f"{nm}_{lab}_phi"] = float(r["phi"][n0:][:, s].mean()); o[f"{nm}_{lab}_psi_circmean"] = float(np.degrees(np.angle(np.exp(1j * np.radians(r["psi"][n0:][:, s])).mean())))
            o[f"{nm}_interior_endo_per_residue"] = endo[:, (NAME == nm) & INT].mean(0).tolist()
        o.update(hbonds_frame0=int(r["hb"][0]), hbonds_mean=float(r["hb"][n0:].mean()), hbonds_last_ns=float(r["hb"][-int(1000 / r["meta"]["save_ps"]):].mean()),
                 end_to_end_mean_nm=float(r["d"][n0:].mean()))
        p = o["HYP_interior_endo"]; o["HYP_interior_dG_endo_minus_exo"] = float(-KT * np.log(p / (1 - p))) if 0 < p < 1 else None
        out["equilibrium"][ff] = o; eq[ff] = r
    g = glob.glob(os.path.join(ROOT, "md_helix", f"helix4_pull_{ff}_seed*"))
    r = load(g[0]) if g else None
    if r:
        L0 = r["meta"]["L0_nm"]; strain = (r["d"] - L0) / L0; force = r["meta"]["k_pull"] * (r["L"] - r["d"]) * 1.66054  # kJ/mol/nm -> pN
        nb = 5; idx = np.array_split(np.arange(len(strain)), nb); o = dict(L0_nm=L0, rate_nm_per_ns=r["meta"]["pull_rate_nm_per_ns"], bins=[])
        for b in idx:
            endo = r["chi2"][b] < 0
            o["bins"].append(dict(strain=float(strain[b].mean()), force_pN=float(force[b].mean()), hbonds=float(r["hb"][b].mean()),
                                  HYP_interior_endo=float(endo[:, (NAME == "HYP") & INT].mean()), PRO_interior_endo=float(endo[:, (NAME == "PRO") & INT].mean()),
                                  HYP_interior_phi=float(r["phi"][b][:, (NAME == "HYP") & INT].mean()), PRO_interior_phi=float(r["phi"][b][:, (NAME == "PRO") & INT].mean()),
                                  HYP_interior_chi2_exo_mean=float(r["chi2"][b][:, (NAME == "HYP") & INT][~endo[:, (NAME == "HYP") & INT]].mean())))
        out["pulling"][ff] = o; pl[ff] = (strain, force, r)
json.dump(out, open(os.path.join(ROOT, "results", "helix_analysis.json"), "w"), indent=1)
for ff, o in out["equilibrium"].items():
    print(ff, {k: round(v, 3) for k, v in o.items() if isinstance(v, (int, float))})
for ff, o in out["pulling"].items():
    print("pull", ff, [(round(b["strain"], 3), round(b["force_pN"]), round(b["hbonds"], 1), round(b["HYP_interior_endo"], 3), round(b["PRO_interior_endo"], 3)) for b in o["bins"]])
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
if eq:
    fig, axs = plt.subplots(1, 3, figsize=(14, 4)); w = 0.38; x = np.arange(len(eq))
    for k, (nm, c) in enumerate((("HYP", "C0"), ("PRO", "C1"))):
        axs[0].bar(x + (k - 0.5) * w, [100 * out["equilibrium"][f][f"{nm}_interior_endo"] for f in eq], w, yerr=[100 * out["equilibrium"][f][f"{nm}_interior_endo_se"] for f in eq], color=c, label=f"{nm.title()} (interior)")
    axs[0].set_xticks(x); axs[0].set_xticklabels(list(eq)); axs[0].set_ylabel("endo pucker (%)"); axs[0].legend(); axs[0].set_title("Pucker inside the triple helix")
    for ff, r in eq.items():
        t = np.arange(len(r["hb"])) * r["meta"]["save_ps"] / 1000; k = max(1, len(t) // 100)
        axs[1].plot(t[::k][:len(t) // k], r["hb"][:len(t) // k * k].reshape(-1, k).mean(1), label=ff)
        axs[2].plot(t[::k][:len(t) // k], 100 * (r["chi2"][:, (NAME == "HYP") & INT] < 0).mean(1)[:len(t) // k * k].reshape(-1, k).mean(1), label=ff)
    axs[1].set_title("Interchain Gly N–H···O=C Pro contacts"); axs[1].set_xlabel("ns"); axs[1].legend(fontsize=7)
    axs[2].set_title("Interior Hyp endo (%) over time"); axs[2].set_xlabel("ns"); fig.tight_layout(); fig.savefig(os.path.join(ROOT, "figs", "fig_helix_pucker.png"), dpi=150)
if pl:
    fig, axs = plt.subplots(1, 3, figsize=(14, 4))
    for ff, (strain, force, r) in pl.items():
        k = max(1, len(strain) // 10); n = len(strain) // k * k; s = 100 * strain[:n].reshape(-1, k).mean(1)
        axs[0].plot(s, force[:n].reshape(-1, k).mean(1), "o-", ms=3, label=ff)
        axs[1].plot(s, 100 * (r["chi2"][:n][:, (NAME == "HYP") & INT] < 0).mean(1).reshape(-1, k).mean(1), label=ff)
        axs[2].plot(s, r["hb"][:n].reshape(-1, k).mean(1), label=ff)
    for a, t in zip(axs, ("Spring force (pN)", "Interior Hyp endo (%)", "Interchain H-bond contacts")): a.set_title(t); a.set_xlabel("strain (%)")
    axs[0].legend(fontsize=7); fig.tight_layout(); fig.savefig(os.path.join(ROOT, "figs", "fig_helix_pull.png"), dpi=150)
