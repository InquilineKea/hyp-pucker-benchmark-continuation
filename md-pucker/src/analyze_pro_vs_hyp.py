#!/usr/bin/env python3
"""Study 1: matched Ace-Pro-NMe vs Ace-Hyp-NMe. Same water, T, P, integrator, protocol; only the 4-OH differs.

Combines (a) umbrella/WHAM pucker free energies for both residues, (b) unbiased 2 x 10 ns Pro MD vs 2 x 20 ns Hyp MD
(populations, transitions, phi/psi), (c) DFT endo-exo energies from hyp_followups if present (electronic energies,
a different observable). Writes results/pro_vs_hyp.json and figs/fig_pro_vs_hyp.png.
"""
import json, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "src"))
import openmm.app as app
from hypbench import analysis as an, build, ffreg, md, geom
import extra_systems  # noqa
import analyze_umbrella
FFS = ["ff99SB", "ff14SB", "ff19SB", "C36m", "C36mGP"]; KT = 0.0019872041 * 300
if not os.path.exists(os.path.join(ROOT, "results", "umbrella_pro_analysis.json")) or "--redo" in sys.argv:
    analyze_umbrella.main("md_umbrella_pro", "umbrella_pro_analysis.json", "fig_umbrella_pmf_pro.png")
U = {k: json.load(open(os.path.join(ROOT, "results", f)))  for k, f in (("HYP", "umbrella_analysis.json"), ("PRO", "umbrella_pro_analysis.json"))}
def unbiased(ff, runs, resname):
    chi, phi, psi, ntr, ns = [], [], [], 0, 0.0; per = []
    for system, seed in runs:
        t = md.load(os.path.join(ROOT, "md", f"{system}_{ff}_seed{seed}"))
        if t is None: continue
        rows = build.residue_table(app.PDBFile(os.path.join(ffreg.ROOT, "structures", md.SYSTEMS[system][0])).topology)
        m = build.measure(rows, t["xyz"].astype(np.float64))[[r["resname"] for r in rows].index(resname)]
        n0 = int(1000 / t["meta"]["save_ps"]); c = np.asarray(m["chi2"])[n0:]
        chi.append(c); phi.append(np.asarray(m["phi"])[n0:]); psi.append(np.asarray(m["psi"])[n0:])
        ntr += int(an.n_transitions(c < 0)); ns += len(c) * t["meta"]["save_ps"] / 1000; per.append(float((c < 0).mean()))
    if not chi or ns < 1: return None
    chi, phi, psi = map(np.concatenate, (chi, phi, psi)); e = chi < 0; p = float(e.mean())
    return dict(ns_analysed=ns, endo=p, endo_per_start=per, dG_endo_minus_exo=float(-KT * np.log(p / (1 - p))) if 0 < p < 1 else None,
                transitions_per_ns=ntr / ns, phi_exo=float(geom.circ_mean(phi[~e])) if (~e).any() else None, phi_endo=float(geom.circ_mean(phi[e])) if e.any() else None,
                ppII_fraction=float(((psi > 100) | (psi < -150)).mean()), alpha_fraction=float(((psi > -90) & (psi < 30)).mean()))
out = dict(force_fields={})
for ff in FFS:
    r = dict(HYP=dict(umbrella=U["HYP"]["summary"].get(ff), unbiased=unbiased(ff, [("dipeptide", 1), ("dipeptide_endo", 2)], "HYP")),
             PRO=dict(umbrella=U["PRO"]["summary"].get(ff), unbiased=unbiased(ff, [("pro_dipeptide", 3), ("pro_dipeptide_endo", 4)], "PRO")))
    if r["HYP"]["umbrella"] and r["PRO"]["umbrella"]:
        h, p = r["HYP"]["umbrella"], r["PRO"]["umbrella"]
        r["hydroxylation_ddG_endo_minus_exo"] = h["dG_endo_minus_exo"] - p["dG_endo_minus_exo"]
        r["hydroxylation_ddG_se"] = float(np.hypot(h["dG_endo_minus_exo_se"], p["dG_endo_minus_exo_se"]))
        r["hydroxylation_d_barrier_from_exo"] = h["barrier_from_exo"] - p["barrier_from_exo"]
    out["force_fields"][ff] = r
a = next((p for p in (os.path.join(ROOT, "..", d, "results", "analog_analysis.json") for d in ("dft-followups", "hyp_followups")) if os.path.exists(p)), None)
if a: out["dft_electronic_energy_reference"] = json.load(open(a))
json.dump(out, open(os.path.join(ROOT, "results", "pro_vs_hyp.json"), "w"), indent=1)
print(f"{'FF':8s} {'dG Pro':>8s} {'dG Hyp':>8s} {'ddG(OH)':>8s} {'bar Pro':>8s} {'bar Hyp':>8s} {'endo% Pro MD':>12s} {'endo% Hyp MD':>12s} {'tr/ns Pro':>9s} {'tr/ns Hyp':>9s}")
for ff, r in out["force_fields"].items():
    if "hydroxylation_ddG_endo_minus_exo" not in r: continue
    f = lambda d, k, s=1: f"{s * d[k]:.2f}" if d and d.get(k) is not None else "-"
    print(f"{ff:8s} {r['PRO']['umbrella']['dG_endo_minus_exo']:8.2f} {r['HYP']['umbrella']['dG_endo_minus_exo']:8.2f} {r['hydroxylation_ddG_endo_minus_exo']:8.2f} "
          f"{r['PRO']['umbrella']['barrier_from_exo']:8.2f} {r['HYP']['umbrella']['barrier_from_exo']:8.2f} {f(r['PRO']['unbiased'], 'endo', 100):>12s} {f(r['HYP']['unbiased'], 'endo', 100):>12s} "
          f"{f(r['PRO']['unbiased'], 'transitions_per_ns'):>9s} {f(r['HYP']['unbiased'], 'transitions_per_ns'):>9s}")
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, axs = plt.subplots(1, 2, figsize=(13, 4.6))
for k, ff in enumerate(FFS):
    for res, ls in (("HYP", "-"), ("PRO", "--")):
        pm = U[res]["pmf_kcal"].get(ff)
        if pm: axs[0].plot(U[res]["mid_deg"], [np.nan if v is None else v for v in pm], ls, color=f"C{k}", label=f"{ff} {res.title()}")
axs[0].set(xlabel="χ2 (deg)   endo < 0 < exo", ylabel="free energy (kcal/mol)", ylim=(0, 8), title="Pucker free energy: Hyp (solid) vs Pro (dashed)"); axs[0].legend(fontsize=6, ncol=2)
ok = [f for f in FFS if "hydroxylation_ddG_endo_minus_exo" in out["force_fields"][f]]; x = np.arange(len(ok))
axs[1].bar(x - 0.2, [out["force_fields"][f]["PRO"]["umbrella"]["dG_endo_minus_exo"] for f in ok], 0.4, label="Pro")
axs[1].bar(x + 0.2, [out["force_fields"][f]["HYP"]["umbrella"]["dG_endo_minus_exo"] for f in ok], 0.4, label="4R-Hyp")
d = out.get("dft_electronic_energy_reference", {})
axs[1].set_xticks(x); axs[1].set_xticklabels(ok); axs[1].axhline(0, color="k", lw=0.5); axs[1].set(ylabel="ΔG(endo−exo) kcal/mol", title="Effect of the 4-OH on pucker free energy (umbrella/WHAM)"); axs[1].legend()
fig.tight_layout(); fig.savefig(os.path.join(ROOT, "figs", "fig_pro_vs_hyp.png"), dpi=150)
