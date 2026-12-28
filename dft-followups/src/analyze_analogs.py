#!/usr/bin/env python3
"""Studies 1 (DFT part) and 2: pucker energetics of Pro, 4R-Hyp, 4S-Hyp and the two 3-Hyp epimers.
Relative electronic energies (kcal/mol), per molecule and per method; methods are never mixed in one difference."""
import json, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
H2K = 627.509474
KINDS = ["pro", "hyp4R", "hyp4S", "hyp3a", "hyp3b"]
recs = [json.loads(l) for l in open(os.path.join(ROOT, "results", "analog_dft.jsonl"))]
pr = {}
for l in open(os.path.join(ROOT, "inputs", "pr_dft_energies.jsonl")):
    r = json.loads(l); pr[(r.get("index"), r.get("method"))] = r
out = {}
for kind in KINDS:
    gp = os.path.join(ROOT, "results", f"analog_geometries_{kind}.json")
    if not os.path.exists(gp): continue
    g = json.load(open(gp)); pts = g["points"]
    face = g["oh_face"]; label = "Pro" if kind == "pro" else f"{face}-{'4' if g['oh_carbon']=='CG' else '3'}-Hyp"
    o = dict(label=label, oh_face=face, oh_carbon=g["oh_carbon"], methods={})
    for m in sorted({r["method"] for r in recs}):
        e = {r["index"]: r["e_tot"] for r in recs if r["kind"] == kind and r["method"] == m}
        if 0 not in e or 1 not in e: continue
        scan = [(p["chi2"], (e[i] - e[0]) * H2K) for i, p in enumerate(pts) if p["scan"] == "pucker" and i in e]
        chi = np.array([s[0] for s in scan]); ee = np.array([s[1] for s in scan])
        d = dict(minima_chi2=[pts[0]["chi2"], pts[1]["chi2"]], endo_minus_exo_minima=(e[1] - e[0]) * H2K, n_scan=len(scan))
        if len(scan) == 13:
            d.update(scan_chi2=chi.tolist(), scan_rel=ee.tolist(), scan_endo_minus_exo=float(ee[chi < 0].min() - ee[chi > 0].min()),
                     barrier_from_lower_min=float(ee[np.abs(chi) <= 15].max() - ee.min()))
        # lowest OH rotamer per pucker (rotamer points that kept their pucker), incl. the 180 deg minimum
        rot = {"exo": [e[0]], "endo": [e[1]]}; flipped = []
        for i, p in enumerate(pts):
            if p["scan"].startswith("ohrot") and i in e:
                pk = p["scan"].split("_")[1]
                if (p["chi2"] > 0) == (pk == "exo"): rot[pk].append(e[i])
                else: flipped.append(f"{p['scan']} {p['label']}")
        d["endo_minus_exo_best_OH_rotamer"] = (min(rot["endo"]) - min(rot["exo"])) * H2K; d["oh_rotamers_that_changed_pucker"] = flipped
        o["methods"][m] = d
    out[kind] = o
# control: hyp4R must reproduce the PR's energies on the PR's geometries (same protocol, re-optimised here)
ctl = {}
for m in ("B3LYP-D3BJ/def2-SVP", "B3LYP-D3BJ/def2-SVP/ddCOSMO(water)"):
    for i in (0, 1):
        mine = [r for r in recs if r["kind"] == "hyp4R" and r["index"] == i and r["method"] == m]
        if mine and (i, m) in pr: ctl[f"{m} idx{i} dE_kcal"] = (mine[0]["e_tot"] - pr[(i, m)]["e_tot"]) * H2K
json.dump(dict(control_vs_PR=ctl, molecules=out, note="single points on GFN2-xTB geometries, psi=150, H-C-O-H=180; exo = chi2>0"),
          open(os.path.join(ROOT, "results", "analog_analysis.json"), "w"), indent=1)
print("control vs PR (kcal/mol):", {k: round(v, 4) for k, v in ctl.items()})
print(f"{'molecule':16s} {'method':10s} {'dE min':>8s} {'dE scan':>8s} {'dE bestOH':>9s} {'barrier':>8s}")
for k, o in out.items():
    for m, d in o["methods"].items():
        print(f"{o['label']:16s} {'water' if 'COSMO' in m else 'gas':10s} {d['endo_minus_exo_minima']:8.2f} {d.get('scan_endo_minus_exo', float('nan')):8.2f} "
              f"{d['endo_minus_exo_best_OH_rotamer']:9.2f} {d.get('barrier_from_lower_min', float('nan')):8.2f}  {d['oh_rotamers_that_changed_pucker']}")
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
for ax, m, t in zip(axs, ("B3LYP-D3BJ/def2-SVP", "B3LYP-D3BJ/def2-SVP/ddCOSMO(water)"), ("gas phase", "implicit water (ddCOSMO)")):
    for k, o in out.items():
        d = o["methods"].get(m)
        if d and "scan_rel" in d: ax.plot(d["scan_chi2"], d["scan_rel"], "o-", ms=3, label=o["label"])
    ax.axhline(0, color="k", lw=0.5); ax.set_title(f"B3LYP-D3(BJ)/def2-SVP, {t}"); ax.set_xlabel("χ2 (deg)   endo < 0 < exo")
axs[0].set_ylabel("E − E(exo minimum) (kcal/mol)"); axs[0].legend(fontsize=8); fig.tight_layout()
fig.savefig(os.path.join(ROOT, "figs", "fig_analog_pucker_dft.png"), dpi=150)
