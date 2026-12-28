#!/usr/bin/env python3
"""Study 4 summary: per-site counterpoise-corrected water binding to exo vs endo Ace-Hyp-NMe.
Gas-phase cluster electronic energies (one optimised placement per site), NOT solvation free energies."""
import json, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = {(r["pucker"], r["site"]): r for r in map(json.loads, open(os.path.join(ROOT, "results", "microsolvation.jsonl")))}
H2K = 627.509474
base = (R[("endo", "none")]["e_solute_min"] - R[("exo", "none")]["e_solute_min"]) * H2K
out = dict(bare_endo_minus_exo_kcal=base, sites={})
print(f"bare solute endo-exo = {base:+.2f} kcal/mol")
print(f"{'site':28s} {'Ebind exo':>9s} {'Ebind endo':>10s} {'endo-exo':>8s} {'cluster endo-exo':>16s}  contacts exo | endo")
for site in [s for (p, s) in R if p == "exo" and s != "none"]:
    a, b = R[("exo", site)], R[("endo", site)]; dd = b["e_bind_kcal"] - a["e_bind_kcal"]
    hb = lambda r: ", ".join(f"{c[0]}-{c[1]} {c[2]:.2f}" for c in r["contacts"] if c[2] < 2.2)
    out["sites"][site] = dict(e_bind_exo=a["e_bind_kcal"], e_bind_endo=b["e_bind_kcal"], e_int_exo=a["e_int_cp_kcal"], e_int_endo=b["e_int_cp_kcal"],
                              e_def_exo=a["e_def_kcal"], e_def_endo=b["e_def_kcal"], ddE_bind_endo_minus_exo=dd, cluster_endo_minus_exo=base + dd,
                              hbonds_exo=hb(a), hbonds_endo=hb(b))
    print(f"{site:28s} {a['e_bind_kcal']:9.2f} {b['e_bind_kcal']:10.2f} {dd:+8.2f} {base + dd:+16.2f}  {hb(a)} | {hb(b)}")
json.dump(out, open(os.path.join(ROOT, "results", "microsolvation_analysis.json"), "w"), indent=1)
