#!/usr/bin/env python3
"""WHAM along chi2 from md_umbrella/<FF>/win_*.npz. Writes results/umbrella_analysis.json and figs/fig_umbrella_pmf.png.

Free energies here are solution free energies along chi2 (other coordinates integrated out); they are compared to the
unbiased-MD populations (same observable) and only qualitatively to DFT electronic energies (different observable).
"""
import glob, json, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KT = 0.0019872041 * 300.0          # kcal/mol
KJ = 1 / 4.184
EDGES = np.arange(-75.0, 75.01, 2.5); MID = 0.5 * (EDGES[1:] + EDGES[:-1])
FFS = ["ff99SB", "ff14SB", "ff19SB", "C36m", "C36mGP"]

def wham(samples, centers, k):
    """samples: list of arrays (deg). Returns PMF (kcal/mol) on MID, nan where empty."""
    H = np.array([np.histogram(s, EDGES)[0] for s in samples], float); N = H.sum(1)
    U = 0.5 * k * KJ * np.radians(MID[None, :] - np.array(centers)[:, None]) ** 2 / KT
    f = np.zeros(len(samples))
    for _ in range(20000):
        P = H.sum(0) / (N[:, None] * np.exp(f[:, None] - U)).sum(0)
        fn = -np.log((P[None, :] * np.exp(-U)).sum(1)); fn -= fn[0]
        if np.abs(fn - f).max() < 1e-9: break
        f = fn
    with np.errstate(divide="ignore"):
        F = -KT * np.log(P)
    return np.where(np.isfinite(F), F, np.nan), P

def summarize(F, P):
    P = np.nan_to_num(P) / np.nansum(P)
    endo, exo = MID < 0, MID > 0
    pe = P[endo].sum()
    top = (np.abs(MID) <= 15)
    b = np.nanmax(F[top]); chi_b = MID[top][np.nanargmax(F[top])]
    return dict(endo_fraction=float(pe), dG_endo_minus_exo=float(-KT * np.log(pe / (1 - pe))),
                barrier_from_exo=float(b - np.nanmin(F[exo])), barrier_from_endo=float(b - np.nanmin(F[endo])),
                chi2_barrier=float(chi_b), chi2_min_exo=float(MID[exo][np.nanargmin(F[exo])]), chi2_min_endo=float(MID[endo][np.nanargmin(F[endo])]))

def main(dirname="md_umbrella", out="umbrella_analysis.json", fig="fig_umbrella_pmf.png", unb_key=None):
    rng = np.random.default_rng(0); res = {}; curves = {}
    for ff in FFS:
        files = sorted(glob.glob(os.path.join(ROOT, dirname, ff, "win_*.npz")))
        if not files: continue
        d = [np.load(f) for f in files]
        S = [x["chi2"].astype(float) for x in d]; C = [float(x["center"]) for x in d]; k = float(d[0]["k_kj_mol_rad2"])
        F, P = wham(S, C, k); F -= np.nanmin(F); r = summarize(F, P)
        # block bootstrap: 5 blocks per window
        boot = []
        for _ in range(100):
            Sb = [np.concatenate([np.array_split(s, 5)[i] for i in rng.integers(0, 5, 5)]) for s in S]
            Fb, Pb = wham(Sb, C, k); boot.append(summarize(Fb, Pb))
        for key in list(r):
            r[key + "_se"] = float(np.std([b[key] for b in boot]))
        # first-half vs second-half consistency
        h = [summarize(*wham([np.array_split(s, 2)[i] for s in S], C, k))["dG_endo_minus_exo"] for i in (0, 1)]
        r.update(n_windows=len(files), ns_per_window=float(len(S[0]) * float(d[0]["save_ps"]) / 1000), k_kj_mol_rad2=k,
                 dG_first_half=h[0], dG_second_half=h[1], min_overlap=float(min(
                     np.minimum(np.histogram(S[i], EDGES, density=True)[0], np.histogram(S[j], EDGES, density=True)[0]).sum() * 2.5
                     for i, j in zip(np.argsort(C)[:-1], np.argsort(C)[1:]))))
        res[ff] = r; curves[ff] = F
        print(ff, {a: round(b, 3) for a, b in r.items()})
    unb = json.load(open(os.path.join(ROOT, "results", "pucker_md_analysis.json")))
    json.dump(dict(method="umbrella sampling on chi2 + WHAM, 300 K, bins 2.5 deg; endo = chi2<0; se = block bootstrap (5 blocks/window)",
                   mid_deg=MID.tolist(), pmf_kcal={k: [None if np.isnan(x) else float(x) for x in v] for k, v in curves.items()}, summary=res),
              open(os.path.join(ROOT, "results", out), "w"), indent=1)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig_, ax = plt.subplots(figsize=(7, 4.5))
    for ff, F in curves.items(): ax.plot(MID, F, label=f"{ff}  ΔG(endo−exo) = {res[ff]['dG_endo_minus_exo']:+.2f} ± {res[ff]['dG_endo_minus_exo_se']:.2f}")
    ax.set_xlim(-55, 55); ax.set_ylim(0, 9); ax.set_xlabel("χ2 (deg)   endo < 0 < exo"); ax.set_ylabel("free energy (kcal/mol)")
    ax.set_title("Hyp ring-pucker free energy in explicit water (umbrella sampling + WHAM)"); ax.legend(fontsize=8); fig_.tight_layout()
    fig_.savefig(os.path.join(ROOT, "figs", fig), dpi=150)

if __name__ == "__main__":
    main(*sys.argv[1:])
