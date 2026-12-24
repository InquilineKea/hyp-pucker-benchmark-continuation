#!/usr/bin/env python3
"""Pucker populations from the explicit-water GPU MD (exo-start seed 1, endo-start seed 2), per force field.

Convention (PR 07_analyze.py): endo = chi2 < 0.  dG(endo-exo) = -kT ln(p_endo/p_exo) at 300 K is a solvated
FREE energy; the DFT numbers shown beside it are electronic energy differences of minima (different observable).
Works on partial data (uses whatever chunks exist).
"""
import json, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import openmm.app as app
from hypbench import analysis as an, build, ffreg, md
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FFS = ["ff99SB", "ff14SB", "ff19SB", "C36m", "C36mGP"]
RUNS = [("dipeptide", 1), ("dipeptide_endo", 2)]
KT = 0.0019872041 * 300.0
DISCARD_PS = 1000.0
old = json.load(open(os.path.join(ROOT, "inputs", "md_summary.json")))["runs"]
dft = json.load(open(os.path.join(ROOT, "inputs", "dft_pucker_reference.json")))
bins = np.linspace(-60, 60, 61)
out = dict(convention="endo = chi2 < 0; dG = -kT ln(p_endo/p_exo), kT = %.4f kcal/mol" % KT, discard_ps=DISCARD_PS,
           dft_reference=dft, force_fields={})
fig, axs = plt.subplots(1, 3, figsize=(17, 4.8))
for ff in FFS:
    rec, chis = dict(runs={}), []
    for system, seed in RUNS:
        d = os.path.join(ROOT, "md", f"{system}_{ff}_seed{seed}")
        t = md.load(d)
        if t is None:
            continue
        top = app.PDBFile(os.path.join(ffreg.ROOT, "structures", md.SYSTEMS[system][0])).topology
        rows = build.residue_table(top)
        k = [i for i, r in enumerate(rows) if r["resname"] == "HYP"][0]
        m = build.measure(rows, t["xyz"].astype(np.float64))[k]
        sp = t["meta"]["save_ps"]
        n0 = int(DISCARD_PS / sp)
        chi2 = np.asarray(m["chi2"])[n0:]
        if len(chi2) < 100:
            continue
        endo = chi2 < 0
        pop = an.population(endo.astype(float), n_blocks=10)
        ntr = int(an.n_transitions(endo))
        rec["runs"][f"{system}_seed{seed}"] = dict(
            ns_analysed=len(chi2) * sp / 1000, start_chi2=float(np.asarray(m["chi2"])[0]), endo=pop["p"],
            endo_se_block=pop["se_block"], endo_first_half=pop["first_half"], endo_second_half=pop["second_half"],
            n_transitions=ntr, transitions_per_ns=ntr / (len(chi2) * sp / 1000),
            cis_amide_frames=int((np.abs(np.asarray(m["omega"])[n0:]) < 90).sum()),
            water=t["meta"]["water"], platform=t["meta"]["platform"])
        chis.append((chi2, np.asarray(m["phi"])[n0:]))
    if not chis:
        continue
    chi2 = np.concatenate([c[0] for c in chis]); phi = np.concatenate([c[1] for c in chis])
    endo = chi2 < 0
    ps = [r["endo"] for r in rec["runs"].values()]
    ses = [r["endo_se_block"] for r in rec["runs"].values()]
    p = float(endo.mean())
    se = float(max(np.sqrt(np.sum(np.square(ses))) / len(ses), abs(ps[0] - ps[-1]) / 2))
    dg = lambda q: float(-KT * np.log(q / (1 - q))) if 0 < q < 1 else None
    lo, hi = min(max(p - se, 1e-6), 1 - 1e-6), min(max(p + se, 1e-6), 1 - 1e-6)
    h, _ = np.histogram(chi2, bins, density=True)
    with np.errstate(divide="ignore"):
        F = -KT * np.log(h)
    c = 0.5 * (bins[1:] + bins[:-1])
    Fex = F[c > 0].min()
    F = F - Fex
    barrier = float(F[np.abs(c) < 12].max()) if np.isfinite(F[np.abs(c) < 12]).all() else None
    from hypbench import geom
    rec.update(endo=p, endo_se=se, start_agreement=abs(ps[0] - ps[-1]) if len(ps) > 1 else None,
               dG_endo_minus_exo_kcal=dg(p), dG_range_kcal=[dg(hi), dg(lo)],
               n_transitions=sum(r["n_transitions"] for r in rec["runs"].values()),
               ns_analysed=sum(r["ns_analysed"] for r in rec["runs"].values()),
               pmf_barrier_from_exo_kcal=barrier,
               phi_mean_exo=float(geom.circ_mean(phi[~endo])) if (~endo).any() else None,
               phi_mean_endo=float(geom.circ_mean(phi[endo])) if endo.any() else None,
               pr_short_md=dict(endo=old[f"dipeptide_{ff}"]["residues"]["HYP"]["endo"], ps=old[f"dipeptide_{ff}"]["ps"],
                                n_transitions=old[f"dipeptide_{ff}"]["residues"]["HYP"]["n_transitions"]),
               mm_gas_minima_endo_minus_exo_kcal=dft["mm_gas_endo_minus_exo"].get(ff))
    out["force_fields"][ff] = rec
    axs[0].plot(c, F, label=ff)
    axs[1].errorbar([ff], [p], yerr=[se], fmt="o", capsize=4)
    for (name, r), mk in zip(rec["runs"].items(), ("^", "v")):
        axs[1].plot([ff], [r["endo"]], mk, color="gray", ms=5)
    if dg(p) is not None:
        axs[2].errorbar([ff], [dg(p)], yerr=[[dg(p) - dg(hi)], [dg(lo) - dg(p)]], fmt="o", capsize=4)
sc = dft["scan"]
axs[0].plot([s["chi2"] for s in sc], [s["gas_rel_kcal"] for s in sc], "k--", label="DFT gas (energy)")
axs[0].plot([s["chi2"] for s in sc], [s["water_rel_kcal"] for s in sc], "k:", label="DFT ddCOSMO (energy)")
axs[0].set(xlabel="chi2 (deg)  [<0 endo, >0 exo]", ylabel="kcal/mol (0 = exo minimum)", ylim=(-1.5, 6),
           title="MD free-energy profile (300 K, explicit water)\nvs DFT electronic-energy scan")
axs[0].legend(fontsize=7)
axs[1].set(ylabel="endo fraction", ylim=(-0.03, 1.03), title="Hyp endo population\n(grey: exo-start ^, endo-start v)")
axs[2].axhline(dft["gas_endo_minus_exo"], color="k", ls="--", label="DFT gas dE")
axs[2].axhline(dft["water_endo_minus_exo"], color="k", ls=":", label="DFT ddCOSMO dE")
axs[2].set(ylabel="dG(endo - exo), kcal/mol", title="Solvated pucker free energy (MD)\nvs DFT minima energy difference")
axs[2].legend(fontsize=8)
fig.tight_layout()
os.makedirs(os.path.join(ROOT, "figs"), exist_ok=True)
fig.savefig(os.path.join(ROOT, "figs", "fig_pucker_md.png"), dpi=150)
json.dump(out, open(os.path.join(ROOT, "results", "pucker_md_analysis.json"), "w"), indent=1)
print(f"{'ff':8s} {'ns':>5s} {'endo':>6s} {'se':>6s} {'exo-start':>9s} {'endo-start':>10s} {'ntrans':>6s} {'dG':>6s} {'barrier':>7s} {'PR endo':>7s} {'MMgas dE':>8s}")
for ff, r in out["force_fields"].items():
    ps = [x["endo"] for x in r["runs"].values()]
    f = lambda v: "   n/a" if v is None else f"{v:6.2f}"
    print(f"{ff:8s} {r['ns_analysed']:5.1f} {r['endo']:6.3f} {r['endo_se']:6.3f} {ps[0]:9.3f} {ps[-1]:10.3f} {r['n_transitions']:6d} "
          f"{f(r['dG_endo_minus_exo_kcal'])} {f(r['pmf_barrier_from_exo_kcal'])} {r['pr_short_md']['endo']:7.2f} {f(r['mm_gas_minima_endo_minus_exo_kcal'])}")
