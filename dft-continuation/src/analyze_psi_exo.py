#!/usr/bin/env python3
"""Analyze the completed 12-point gas-phase B3LYP-D3(BJ)/def2-SVP psi_exo curve vs MM force fields."""
import csv
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HARTREE_KCAL = 627.509474
METHOD = "B3LYP-D3BJ/def2-SVP"
FFS = ["ff99SB", "ff14SB", "ff19SB", "C36m", "C36mGP"]
LAB = {
    "ff99SB": "ff99SB",
    "ff14SB": "ff14SB",
    "ff19SB": "ff19SB",
    "C36m": "CHARMM36m",
    "C36mGP": "CHARMM36mGP",
}
COL = {
    "ff99SB": "#2a78d6",
    "ff14SB": "#eb6834",
    "ff19SB": "#1baf7a",
    "C36m": "#eda100",
    "C36mGP": "#e87ba4",
}
MRK = {"ff99SB": "o", "ff14SB": "s", "ff19SB": "^", "C36m": "D", "C36mGP": "v"}
DASH = {"ff99SB": "-", "ff14SB": "-", "ff19SB": "-", "C36m": "-", "C36mGP": (0, (4, 2))}


def load_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def compute_ranks(vals, tol):
    """Exact rank helper from scripts/10_rank.py (average ranks with tie tolerance)."""
    order = sorted(FFS, key=lambda f: vals[f])
    groups, cur = [], [order[0]]
    for f in order[1:]:
        if vals[f] - vals[cur[0]] <= tol:
            cur.append(f)
        else:
            groups.append(cur)
            cur = [f]
    groups.append(cur)
    out, pos = {}, 1
    for g in groups:
        r = pos + (len(g) - 1) / 2
        for f in g:
            out[f] = r
        pos += len(g)
    return out


def analyze(root):
    inputs_dir = os.path.join(root, "inputs")
    results_dir = os.path.join(root, "results")
    figs_dir = os.path.join(root, "figs")
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(figs_dir, exist_ok=True)

    G = json.load(open(os.path.join(inputs_dir, "qm_geometries.json"), "r", encoding="utf-8"))
    pts = G["points"]
    MM = json.load(open(os.path.join(inputs_dir, "mm_energies.json"), "r", encoding="utf-8"))
    prior_qm_mm = json.load(open(os.path.join(inputs_dir, "qm_vs_mm.json"), "r", encoding="utf-8"))
    prior_ranking = json.load(open(os.path.join(inputs_dir, "ranking.json"), "r", encoding="utf-8"))

    orig_dft = load_jsonl(os.path.join(inputs_dir, "dft_energies.jsonl"))
    ctrl_dft = load_jsonl(os.path.join(results_dir, "control_reproduction.jsonl"))
    new_dft = load_jsonl(os.path.join(results_dir, "psi_exo_new_dft.jsonl"))
    failures = load_jsonl(os.path.join(results_dir, "failures.jsonl"))

    orig_map = {(r["index"], r["method"]): r for r in orig_dft}
    new_map = {(r["index"], r["method"]): r for r in new_dft if r.get("status") == "ok" and r.get("converged")}

    # Reference zero: index 0 (minimum / exo), matching scripts/07_analyze.py
    i_exo = next(i for i, p in enumerate(pts) if p["scan"] == "minimum" and p["label"] == "exo")
    assert i_exo == 0
    e_dft_ref = orig_map[(i_exo, METHOD)]["e_tot"]
    e_xtb_ref = pts[i_exo]["e_xtb"]

    psi_indices = [i for i, p in enumerate(pts) if p["scan"] == "psi_exo"]
    psi_indices.sort(key=lambda i: pts[i]["constraints"]["psi"])

    rows = []
    missing_indices = []
    for i in psi_indices:
        p = pts[i]
        if (i, METHOD) in orig_map:
            drec = orig_map[(i, METHOD)]
            source = "original"
        elif (i, METHOD) in new_map:
            drec = new_map[(i, METHOD)]
            source = "new"
        else:
            missing_indices.append(i)
            continue

        e_dft_rel = (drec["e_tot"] - e_dft_ref) * HARTREE_KCAL
        e_xtb_rel = (p["e_xtb"] - e_xtb_ref) * HARTREE_KCAL
        mm_rel = {ff: MM[ff][i]["e_mm"] - MM[ff][i_exo]["e_mm"] for ff in FFS}
        mm_err = {ff: mm_rel[ff] - e_dft_rel for ff in FFS}
        rows.append({
            "index": i,
            "label": p["label"],
            "psi": float(p["constraints"]["psi"]),
            "phi": float(p["phi"]),
            "chi2": float(p["chi2"]),
            "omega": float(p["omega"]),
            "source": source,
            "converged": bool(drec["converged"]),
            "nbas": int(drec["nbas"]),
            "seconds": float(drec["seconds"]),
            "e_dft_hartree": float(drec["e_tot"]),
            "e_disp_hartree": float(drec["e_disp"]),
            "dft_rel_kcal": float(e_dft_rel),
            "xtb_rel_kcal": float(e_xtb_rel),
            "mm_rel_kcal": mm_rel,
            "mm_minus_dft_kcal": mm_err,
        })

    # Verify exact agreement with prior 6-point analysis on the original subset
    orig_rows = [r for r in rows if r["source"] == "original"]
    prior_psi = prior_qm_mm["scans"]["psi_exo"]
    assert [r["psi"] for r in orig_rows] == prior_psi["x"], "Original psi_exo x-grid mismatch"
    assert np.allclose([r["dft_rel_kcal"] for r in orig_rows], prior_psi["dft"], atol=1e-12), "Original DFT rel mismatch"
    for ff in FFS:
        assert np.allclose([r["mm_rel_kcal"][ff] for r in orig_rows], prior_psi["mm"][ff], atol=1e-12), f"MM {ff} mismatch"

    def summarize_subset(subset_rows):
        e_q = np.array([r["dft_rel_kcal"] for r in subset_rows])
        stats = {"n_points": len(subset_rows), "rmse": {}, "rmse_centered": {}, "max_abs": {}, "max_signed": {}, "max_at_psi": {}, "max_source": {}}
        for ff in FFS:
            e_m = np.array([r["mm_rel_kcal"][ff] for r in subset_rows])
            d = e_m - e_q
            kmax = int(np.argmax(np.abs(d)))
            stats["rmse"][ff] = float(np.sqrt(np.mean(d ** 2)))
            stats["rmse_centered"][ff] = float(np.sqrt(np.mean((d - d.mean()) ** 2)))
            stats["max_abs"][ff] = float(np.abs(d[kmax]))
            stats["max_signed"][ff] = float(d[kmax])
            stats["max_at_psi"][ff] = float(subset_rows[kmax]["psi"])
            stats["max_source"][ff] = subset_rows[kmax]["source"]
        vals = list(stats["rmse"].values())
        stats["rmse_spread_kcal"] = float(max(vals) - min(vals))
        cvals = list(stats["rmse_centered"].values())
        stats["rmse_centered_spread_kcal"] = float(max(cvals) - min(cvals))
        return stats

    stats_6pt = summarize_subset(orig_rows)
    stats_12pt = summarize_subset(rows)
    stats_new6 = summarize_subset([r for r in rows if r["source"] == "new"])

    # Largest verified discrepancy across all 12 points x 5 force fields
    all_errs = []
    for r in rows:
        for ff in FFS:
            err = r["mm_minus_dft_kcal"][ff]
            all_errs.append({
                "ff": ff,
                "index": r["index"],
                "label": r["label"],
                "psi": r["psi"],
                "source": r["source"],
                "dft_rel_kcal": r["dft_rel_kcal"],
                "mm_rel_kcal": r["mm_rel_kcal"][ff],
                "mm_minus_dft_kcal": err,
                "abs_err_kcal": abs(err),
            })
    all_errs.sort(key=lambda x: x["abs_err_kcal"], reverse=True)
    largest_overall = all_errs[0]
    largest_on_new = next(e for e in all_errs if e["source"] == "new")

    # Ranking impact analysis
    # 1) Strict prior protocol: dft_psi_scan_rmse_kcal is UNRANKED in scripts/10_rank.py
    strict_order = prior_ranking["order"]
    psi_order_6pt = sorted(FFS, key=lambda f: stats_6pt["rmse"][f])
    psi_order_12pt = sorted(FFS, key=lambda f: stats_12pt["rmse"][f])
    psi_ranks_6pt = compute_ranks(stats_6pt["rmse"], 0.1)
    psi_ranks_12pt = compute_ranks(stats_12pt["rmse"], 0.1)

    # 2) Sensitivity check: what if dft_psi_scan_rmse_kcal (tol=0.1) WERE included as a 7th criterion?
    crit_with_psi = dict(prior_ranking["criteria"])
    crit_with_psi["dft_psi_scan_rmse_kcal"] = stats_12pt["rmse"]
    rk_with_psi = dict(prior_ranking["ranks"])
    rk_with_psi["dft_psi_scan_rmse_kcal"] = psi_ranks_12pt
    mean_rank_with_psi = {ff: float(np.mean([rk_with_psi[c][ff] for c in crit_with_psi])) for ff in FFS}
    dft_rank_with_psi = {ff: float(np.mean([rk_with_psi[c][ff] for c in crit_with_psi if c.startswith("dft")])) for ff in FFS}
    order_with_psi = sorted(FFS, key=lambda f: (mean_rank_with_psi[f], prior_ranking["mean_rank"][f]))
    dft_order_prior = sorted(FFS, key=lambda f: prior_ranking["mean_rank_dft_only"][f])
    dft_order_with_psi = sorted(FFS, key=lambda f: dft_rank_with_psi[f])

    analysis_out = {
        "method": METHOD,
        "reference_zero": {"index": i_exo, "scan": "minimum", "label": "exo", "e_dft_hartree": e_dft_ref},
        "control_reproduction": ctrl_dft,
        "n_psi_exo_planned": len(psi_indices),
        "n_psi_exo_completed": len(rows),
        "missing_indices": missing_indices,
        "n_failures": len(failures),
        "points": rows,
        "stats_prior_6pt": stats_6pt,
        "stats_completed_12pt": stats_12pt,
        "stats_new_6pt_only": stats_new6,
        "largest_discrepancy_overall": largest_overall,
        "largest_discrepancy_new_points": largest_on_new,
        "top5_discrepancies": all_errs[:5],
        "ranking_impact": {
            "strict_protocol_note": "scripts/10_rank.py keeps dft_psi_scan_rmse_kcal unranked; prior 6-criterion ranking and order are unchanged.",
            "strict_order_unchanged": True,
            "strict_order": strict_order,
            "psi_rmse_order_6pt": psi_order_6pt,
            "psi_rmse_order_12pt": psi_order_12pt,
            "psi_ranks_6pt_tol0.1": psi_ranks_6pt,
            "psi_ranks_12pt_tol0.1": psi_ranks_12pt,
            "sensitivity_if_psi_ranked_7th_criterion": {
                "mean_rank_prior": prior_ranking["mean_rank"],
                "mean_rank_with_psi": mean_rank_with_psi,
                "order_prior": strict_order,
                "order_with_psi": order_with_psi,
                "order_changed": order_with_psi != strict_order,
                "dft_only_mean_rank_prior": prior_ranking["mean_rank_dft_only"],
                "dft_only_mean_rank_with_psi": dft_rank_with_psi,
                "dft_only_order_prior": dft_order_prior,
                "dft_only_order_with_psi": dft_order_with_psi,
            },
        },
    }

    with open(os.path.join(results_dir, "psi_exo_analysis.json"), "w", encoding="utf-8") as f:
        json.dump(analysis_out, f, indent=2)

    # Write CSV table
    csv_path = os.path.join(results_dir, "psi_exo_table.csv")
    fieldnames = (
        ["index", "label", "psi_deg", "source", "e_dft_hartree", "dft_rel_kcal", "xtb_rel_kcal"]
        + [f"{ff}_rel_kcal" for ff in FFS]
        + [f"{ff}_minus_dft_kcal" for ff in FFS]
    )
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            rec = {
                "index": r["index"],
                "label": r["label"],
                "psi_deg": r["psi"],
                "source": r["source"],
                "e_dft_hartree": f"{r['e_dft_hartree']:.10f}",
                "dft_rel_kcal": f"{r['dft_rel_kcal']:.4f}",
                "xtb_rel_kcal": f"{r['xtb_rel_kcal']:.4f}",
            }
            for ff in FFS:
                rec[f"{ff}_rel_kcal"] = f"{r['mm_rel_kcal'][ff]:.4f}"
                rec[f"{ff}_minus_dft_kcal"] = f"{r['mm_minus_dft_kcal'][ff]:+.4f}"
            w.writerow(rec)

    # Plot 2-panel comparison figure
    INK, INK2, MUTED, SURF, GRID = "#0b0b0b", "#52514e", "#8a8983", "#fcfcfb", "#e6e5e0"
    plt.rcParams.update({
        "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK2,
        "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
        "axes.spines.right": False, "figure.facecolor": SURF, "axes.facecolor": SURF,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlecolor": INK,
        "legend.frameon": False, "savefig.facecolor": SURF, "font.family": "DejaVu Sans",
    })

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.6, 6.8), sharex=True, gridspec_kw={"height_ratios": [1.35, 1.0]})
    x = np.array([r["psi"] for r in rows])
    y_dft = np.array([r["dft_rel_kcal"] for r in rows])
    y_xtb = np.array([r["xtb_rel_kcal"] for r in rows])
    is_new = np.array([r["source"] == "new" for r in rows])

    ax1.plot(x, y_dft, color=INK, lw=2.2, zorder=5, label="DFT B3LYP-D3(BJ)/def2-SVP (12 pts)")
    ax1.scatter(x[~is_new], y_dft[~is_new], color=INK, s=36, zorder=6, label="DFT original (6 pts)")
    ax1.scatter(x[is_new], y_dft[is_new], facecolor=SURF, edgecolor=INK, lw=1.8, s=46, zorder=7, label="DFT new (6 pts)")
    ax1.plot(x, y_xtb, color=MUTED, lw=1.1, ls=":", zorder=2, label="GFN2-xTB (geometry level)")
    for ff in FFS:
        ym = np.array([r["mm_rel_kcal"][ff] for r in rows])
        ax1.plot(x, ym, color=COL[ff], lw=1.8, ls=DASH[ff], marker=MRK[ff], ms=4, label=f"{LAB[ff]} (RMSE {stats_12pt['rmse'][ff]:.2f})")
    ax1.axhline(0, color=MUTED, lw=0.7, ls="--")
    ax1.set_ylabel("Energy relative to exo minimum (kcal/mol)")
    ax1.set_title("Ace-Hyp-NMe gas-phase ψ-exo scan (12/12 B3LYP-D3BJ/def2-SVP points)")
    ax1.legend(fontsize=7.5, ncol=2, loc="upper right")

    for ff in FFS:
        err = np.array([r["mm_minus_dft_kcal"][ff] for r in rows])
        ax2.plot(x, err, color=COL[ff], lw=1.8, ls=DASH[ff], marker=MRK[ff], ms=4, label=LAB[ff])
    ax2.axhline(0, color=INK, lw=0.9)
    # Annotate largest verified discrepancy in open space inside panel
    ld = largest_overall
    ax2.set_ylim(-2.4, 4.4)
    ax2.annotate(
        f"Max |err|: {LAB[ld['ff']]} at ψ={ld['psi']:+.0f}°\n({ld['mm_minus_dft_kcal']:+.2f} kcal/mol, {ld['source']})",
        xy=(ld["psi"], ld["mm_minus_dft_kcal"]),
        xytext=(-48, 3.05),
        fontsize=7.5,
        color=INK,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": SURF, "edgecolor": GRID, "lw": 0.8},
        arrowprops={"arrowstyle": "->", "color": INK, "lw": 0.9},
    )
    ax2.set_xlabel("ψ = N–Cα–C–N (deg), constrained; ring held Cγ-exo (χ2 = 29.77°)")
    ax2.set_ylabel("MM − DFT (kcal/mol)")
    ax2.set_title("Signed force-field discrepancy along ψ-exo")
    ax2.set_xticks(np.arange(-150, 181, 30))
    fig.tight_layout()
    fig_path = os.path.join(figs_dir, "fig_psi_exo_12pt_comparison.png")
    fig.savefig(fig_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Print summary to stdout
    print(f"Completed psi_exo: {len(rows)}/{len(psi_indices)} points (missing={missing_indices}, failures={len(failures)})")
    print("\n12-point psi_exo relative energies (kcal/mol, ref = idx 0 minimum/exo):")
    hdr = f"{'idx':>3s} {'psi':>5s} {'src':>4s} {'DFT':>8s} {'xTB':>8s} " + " ".join(f"{ff:>8s}" for ff in FFS)
    print(hdr)
    for r in rows:
        vals = " ".join(f"{r['mm_rel_kcal'][ff]:8.2f}" for ff in FFS)
        print(f"{r['index']:3d} {r['psi']:5.0f} {r['source'][:4]:>4s} {r['dft_rel_kcal']:8.2f} {r['xtb_rel_kcal']:8.2f} {vals}")

    print("\nRMSE (kcal/mol) — prior 6pt vs completed 12pt:")
    for ff in FFS:
        print(
            f"  {ff:7s}: 6pt={stats_6pt['rmse'][ff]:.3f} (cent {stats_6pt['rmse_centered'][ff]:.3f}, max {stats_6pt['max_signed'][ff]:+.2f}@{stats_6pt['max_at_psi'][ff]:+.0f}°) | "
            f"12pt={stats_12pt['rmse'][ff]:.3f} (cent {stats_12pt['rmse_centered'][ff]:.3f}, max {stats_12pt['max_signed'][ff]:+.2f}@{stats_12pt['max_at_psi'][ff]:+.0f}° [{stats_12pt['max_source'][ff]}])"
        )
    print(f"  Spread (max-min RMSE): 6pt={stats_6pt['rmse_spread_kcal']:.3f} -> 12pt={stats_12pt['rmse_spread_kcal']:.3f} kcal/mol")
    print(f"\nLargest verified discrepancy overall: {largest_overall['ff']} at psi={largest_overall['psi']:+.0f}° (idx={largest_overall['index']}, {largest_overall['source']}): "
          f"MM={largest_overall['mm_rel_kcal']:+.2f} vs DFT={largest_overall['dft_rel_kcal']:+.2f} -> {largest_overall['mm_minus_dft_kcal']:+.2f} kcal/mol")
    print(f"Largest discrepancy on NEW points:    {largest_on_new['ff']} at psi={largest_on_new['psi']:+.0f}° (idx={largest_on_new['index']}): "
          f"MM={largest_on_new['mm_rel_kcal']:+.2f} vs DFT={largest_on_new['dft_rel_kcal']:+.2f} -> {largest_on_new['mm_minus_dft_kcal']:+.2f} kcal/mol")
    print("\nRanking impact:")
    print("  Strict protocol (psi unranked):", strict_order)
    print("  psi RMSE order 6pt -> 12pt:", psi_order_6pt, "->", psi_order_12pt)
    print("  If psi ranked as 7th criterion (tol=0.1):", order_with_psi, "(changed:", order_with_psi != strict_order, ")")
    print("  DFT-only mean rank prior -> with psi:",
          {k: round(v, 2) for k, v in prior_ranking["mean_rank_dft_only"].items()}, "->",
          {k: round(v, 2) for k, v in dft_rank_with_psi.items()})


if __name__ == "__main__":
    root = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    analyze(root)
