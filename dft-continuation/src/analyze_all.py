#!/usr/bin/env python3
"""All five B3LYP-D3(BJ)/def2-SVP scans vs MM (same conventions as scripts/07_analyze.py: zero at index 0,
MM = restrained-minimised e_mm) plus the functional/basis sensitivity table. Methods are never mixed in one curve."""
import csv
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_psi_exo import COL, DASH, FFS, HARTREE_KCAL as H, LAB, MRK, compute_ranks, load_jsonl  # noqa: E402

SVP = "B3LYP-D3BJ/def2-SVP"
SCANS = {"pucker": "chi2", "psi_exo": "psi", "psi_endo": "psi", "phi_exo": "phi", "phi_endo": "phi"}


def main(root):
    inp, res = os.path.join(root, "inputs"), os.path.join(root, "results")
    G = json.load(open(os.path.join(inp, "qm_geometries.json")))["points"]
    MM = json.load(open(os.path.join(inp, "mm_energies.json")))
    prior = json.load(open(os.path.join(inp, "qm_vs_mm.json")))
    planned = json.load(open(os.path.join(inp, "dft_planned_jobs.json")))
    DFT, SRC = {}, {}
    for name, src in (("psi_exo_new_dft.jsonl", "new"), ("remaining_dft.jsonl", "new")):
        for r in load_jsonl(os.path.join(res, name)):
            if r.get("converged"):
                DFT[(r["index"], r["method"])], SRC[(r["index"], r["method"])] = r["e_tot"], src
    for r in load_jsonl(os.path.join(inp, "dft_energies.jsonl")):  # original records take precedence
        DFT[(r["index"], r["method"])], SRC[(r["index"], r["method"])] = r["e_tot"], "original"
    not_done = [j for j in planned if (j["index"], j["method"]) not in DFT]
    rel = lambda m, i: (DFT[(i, m)] - DFT[(0, m)]) * H if (i, m) in DFT and (0, m) in DFT else None

    out = dict(n_planned=len(planned), n_done=len(planned) - len(not_done), not_done=not_done, scans={}, sensitivity={})
    rows = []
    for scan, xkey in SCANS.items():
        pts = sorted((i for i, p in enumerate(G) if p["scan"] == scan and (i, SVP) in DFT), key=lambda i: G[i]["constraints"][xkey])
        e_q = np.array([rel(SVP, i) for i in pts])
        rec = dict(xkey=xkey, x=[G[i]["constraints"][xkey] for i in pts], index=pts, source=[SRC[(i, SVP)] for i in pts],
                   dft=e_q.tolist(), mm={}, rmse={}, rmse_centered={}, max_abs={}, max_at={})
        for ff in FFS:
            e_m = np.array([MM[ff][i]["e_mm"] - MM[ff][0]["e_mm"] for i in pts])
            d = e_m - e_q
            k = int(np.abs(d).argmax())
            rec["mm"][ff] = e_m.tolist()
            rec["rmse"][ff] = float(np.sqrt((d ** 2).mean()))
            rec["rmse_centered"][ff] = float(np.sqrt(((d - d.mean()) ** 2).mean()))
            rec["max_abs"][ff], rec["max_at"][ff] = float(abs(d[k])), dict(x=rec["x"][k], index=pts[k], signed=float(d[k]))
            for n, i in enumerate(pts):
                rows.append(dict(scan=scan, index=i, x=rec["x"][n], source=rec["source"][n], ff=ff,
                                 dft_rel_kcal=round(e_q[n], 4), mm_rel_kcal=round(e_m[n], 4), mm_minus_dft_kcal=round(d[n], 4)))
        rec["rmse_spread"] = max(rec["rmse"].values()) - min(rec["rmse"].values())
        rec["rank_tol0.1"] = compute_ranks(rec["rmse"], 0.1)
        if scan in prior["scans"] and scan == "pucker":
            assert np.allclose(rec["dft"], prior["scans"][scan]["dft"], atol=1e-12)
        out["scans"][scan] = rec
    for m in ("B3LYP-D3BJ/def2-TZVP", "PBE0-D3BJ/def2-SVP", "M06-2X/def2-SVP", SVP):
        out["sensitivity"][m] = dict(endo_minus_exo=rel(m, 1), barrier_chi2_0=rel(m, 8), source=SRC.get((0, m)))
    out["mm_minima"] = prior["mm_minima"]
    # psi error by pucker: is the psi error pucker-specific?
    pe, pn = out["scans"]["psi_exo"], out["scans"]["psi_endo"]
    out["psi_error_exo_vs_endo"] = {ff: dict(zip(pe["x"], zip((np.array(pe["mm"][ff]) - pe["dft"]).round(3).tolist(),
                                                              (np.array(pn["mm"][ff]) - pn["dft"]).round(3).tolist()))) for ff in FFS}
    out["dft_endo_minus_exo_vs_psi"] = dict(zip(pe["x"], (np.array(pn["dft"]) - np.array(pe["dft"])).round(3).tolist()))
    out["mm_endo_minus_exo_vs_psi"] = {ff: dict(zip(pe["x"], (np.array(pn["mm"][ff]) - np.array(pe["mm"][ff])).round(3).tolist())) for ff in FFS}
    json.dump(out, open(os.path.join(res, "all_scans_analysis.json"), "w"), indent=1)
    with open(os.path.join(res, "all_scans_table.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    fig, axs = plt.subplots(2, 4, figsize=(17, 7.5), sharex="col", gridspec_kw=dict(height_ratios=[2, 1]))
    for c, scan in enumerate(("psi_exo", "psi_endo", "phi_exo", "phi_endo")):
        r = out["scans"][scan]
        x, q = np.array(r["x"]), np.array(r["dft"])
        axs[0, c].plot(x, q, "k-o", lw=2.2, ms=6, label="DFT B3LYP-D3(BJ)/def2-SVP", zorder=5)
        for ff in FFS:
            axs[0, c].plot(x, r["mm"][ff], color=COL[ff], marker=MRK[ff], ls=DASH[ff], ms=4, lw=1.3, label=LAB[ff])
            axs[1, c].plot(x, np.array(r["mm"][ff]) - q, color=COL[ff], marker=MRK[ff], ls=DASH[ff], ms=4, lw=1.3)
        axs[1, c].axhline(0, color="k", lw=0.8)
        axs[0, c].set_title(f"{scan} ({len(x)} pts)")
        axs[1, c].set_xlabel(("ψ" if r["xkey"] == "psi" else "φ") + " (deg)")
        for a in axs[:, c]:
            a.grid(alpha=0.25)
    axs[0, 0].set_ylabel("E − E(exo min) (kcal/mol)")
    axs[1, 0].set_ylabel("MM − DFT (kcal/mol)")
    axs[0, 0].legend(fontsize=8, frameon=False)
    fig.suptitle("Ace-Hyp-NMe gas phase: force fields vs DFT single points on GFN2-xTB geometries", y=0.995)
    fig.tight_layout()
    fig.savefig(os.path.join(root, "figs", "fig_all_scans_comparison.png"), dpi=150)

    for scan, r in out["scans"].items():
        print(f"{scan:9s} n={len(r['x']):2d} RMSE " + " ".join(f"{ff}={r['rmse'][ff]:.2f}" for ff in FFS)
              + f" | spread {r['rmse_spread']:.2f} | worst " + max(((ff, r['max_at'][ff]) for ff in FFS), key=lambda t: abs(t[1]['signed'])).__repr__())
    print("sensitivity", json.dumps(out["sensitivity"]))
    print("DFT endo-exo vs psi", out["dft_endo_minus_exo_vs_psi"])
    for ff in FFS:
        print(ff, out["mm_endo_minus_exo_vs_psi"][ff])
    print("not_done", not_done)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
