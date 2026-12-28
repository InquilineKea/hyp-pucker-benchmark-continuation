"""Systems added by the follow-up studies (registered into hypbench.md.SYSTEMS at import; hypbench itself is unchanged).

pro_dipeptide / pro_dipeptide_endo : Ace-Pro-NMe, GFN2-xTB exo/endo minima built from the PR's Hyp exo minimum by
    replacing OH with H (hyp_followups/src/build_analogs.py), same 2.8 nm box as the Hyp dipeptide.
helix4 : (Pro-Hyp-Gly)4 x 3 from 1CAG residues 16-27 / 46-57 / 76-87 via the PR's build.build_capped.
"""
import json, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import openmm.app as app
from hypbench import build, md
S = os.path.join(ROOT, "structures")
ANALOG = os.path.join(ROOT, "..", "hyp_followups", "results", "analog_geometries_pro.json")

def make_pro():
    g = json.load(open(ANALOG))
    hyp = app.PDBFile(os.path.join(S, "ace_hyp_nme.pdb")).topology
    ren = {"OD1": "HG3", "HG": "HG2", "HD22": "HD2", "HD23": "HD3"}
    for k, fn in ((0, "ace_pro_nme.pdb"), (1, "ace_pro_nme_endo.pdb")):
        top = app.Topology(); ch = top.addChain("A"); amap = {}
        for res in hyp.residues():
            r = top.addResidue("PRO" if res.name == "HYP" else res.name, ch, id=res.id)
            for a in res.atoms():
                if a.name == "HD1" and res.name == "HYP": continue
                el = app.element.hydrogen if (res.name == "HYP" and a.name == "OD1") else a.element
                amap[a] = top.addAtom(ren.get(a.name, a.name) if res.name == "HYP" else a.name, el, r)
        for b in hyp.bonds():
            if b[0] in amap and b[1] in amap: top.addBond(amap[b[0]], amap[b[1]])
        assert [a.element.symbol for a in top.atoms()] == g["symbols"]
        build.write_pdb(os.path.join(S, fn), top, np.array(g["points"][k]["xyz"]) / 10)

def make_helix4():
    top, pos = build.build_capped([("A", 16, 27), ("B", 46, 57), ("C", 76, 87)])
    build.write_pdb(os.path.join(S, "pog4_triple_helix.pdb"), top, pos)

md.SYSTEMS.update({"pro_dipeptide": ("ace_pro_nme.pdb", (2.8, 2.8, 2.8)), "pro_dipeptide_endo": ("ace_pro_nme_endo.pdb", (2.8, 2.8, 2.8)),
                   "helix4": ("pog4_triple_helix.pdb", None)})
if __name__ == "__main__":
    make_pro(); make_helix4()
