"""Deepen the eye white of an assembled head: the source head's concave bowl (vroidfit_bowl.py) is pushed EXTRA_D
x its bulge deeper, behind a flat iris disc set FLAT_IRIS_MM behind the rim's mean plane (vroidfit_gaze.py
--flat-iris). Only the eyeball rows move; the other rows and the expressions are copied.
The symmetrized copy takes the source's symmetrized rows and, for the eyeball rows, its symmetrizing map
(sym.json) applied to the deepened rows.
Usage: python module3_vroid_rig/vroidfit_eye7.py [--from <src>] [--tag <tag>] <stem>
  -> outputs/vroidfit/<tag>/asm/<stem>/ (asm.npz, asm.json, morphs.npz), <tag>_sym/asm/<stem>/ (asm.npz, sym.json, morphs.npz)
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / _d) for _d in ("module1_perception", "module2_vroid_fitter", "module3_vroid_rig", "module4_skin_bake", "evaluation") if str(Path(__file__).resolve().parents[1] / _d) not in sys.path]
import vroidfit_common as vc  # noqa: E402
import vroidfit_bowl as vb  # noqa: E402

EXTRA_D = 0.35
FLAT_IRIS_MM = 1.0
D_MIRROR = np.array([-1.0, 1.0, 1.0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stems", nargs="*", default=["AN_A01"])
    ap.add_argument("--from", dest="src", default="final5")
    ap.add_argument("--tag", default="final7")
    ap.add_argument("--extra-d", type=float, default=EXTRA_D)
    ap.add_argument("--sym-eye-rings", type=int, default=0,
                    help="--sym-eye reaches its A only this many rings in from the eyeball's boundary (0 = everywhere)")
    ap.add_argument("--sym-eye-no-lid", action="store_true", help="--sym-eye leaves the lid lining as built")
    ap.add_argument("--sym-eye-lid-a", type=float, default=None, help="the lid lining's own A (default: --sym-eye's)")
    ap.add_argument("--sym-eye", type=float, default=None,
                    help="on the symmetrized copy the eyeball rows and the lid lining's own rows go this far to their mirror (0.5 = exact)")
    a = ap.parse_args()
    mirror = np.load(vc.OUT / "template_asm" / "mirror_index.npy")
    mm = float(np.load(vc.OUT / "template_full.npz")["H_m"]) * 1000
    for s in a.stems:
        stem = vc.stem_of(s)
        src, dst = vc.OUT / a.src / "asm" / stem, vc.OUT / a.tag / "asm" / stem
        dst.mkdir(parents=True, exist_ok=True)
        z = np.load(src / "asm.npz", allow_pickle=True)
        assert vb.is_bowl(z), "the source must have the bowl eyes"
        V0 = z["V"].astype(np.float64)
        V2, brec = vb.make_bowl(V0, z["F"], z["part_name"], D=a.extra_d)
        moved = np.nonzero(np.abs(V2 - V0).max(1) > 0)[0]
        eye_rows = np.unique(z["F"][np.char.startswith(z["part_name"].astype(str), "eye")])
        assert np.isin(moved, eye_rows).all(), "a row outside the eyeballs moved"
        out = {k: z[k] for k in z.files if k != "V"}
        V2f = V0.astype(np.float32)
        V2f[eye_rows] = V2[eye_rows].astype(np.float32)
        out["V"] = V2f
        np.savez(dst / "asm.npz", **out)
        rec = json.loads((src / "asm.json").read_text())
        rec["eye7"] = {"from": f"{a.src}/asm/{stem}/asm.npz", "extra_D": a.extra_d,
                       "bowl_D_total": round(float(rec.get("eye_bowl", {}).get("params", {}).get("D", 2.0)) + a.extra_d, 3),
                       "flat_iris_behind_rim_mean_mm": FLAT_IRIS_MM, "rows_moved": int(len(moved)),
                       "extra_push_per_eye": {k: {kk: v[kk] for kk in ("push_max_mm", "min_gap_to_back_half")} for k, v in brec.items()},
                       "about": "the eye white: the bowl pushed extra_D x bulge x phi deeper along the socket normal; "
                                "the iris: a flat disc (module3_vroid_rig/vroidfit_gaze.py --flat-iris); nothing else moved"}
        b5 = rec.get("eye_bowl", {}).get("per_eye", {})
        rec["eye7"]["bottom_below_rim_mean_mm"] = {k: round(b5[k]["bottom_below_rim_mean_mm"] + a.extra_d * b5[k]["bulge_mm"], 2)
                                                   for k in b5}
        (dst / "asm.json").write_text(json.dumps(rec, indent=1))
        shutil.copy2(src / "morphs.npz", dst / "morphs.npz")
        ssrc, sdst = vc.OUT / (a.src + "_sym") / "asm" / stem, vc.OUT / (a.tag + "_sym") / "asm" / stem
        sdst.mkdir(parents=True, exist_ok=True)
        zs = np.load(ssrc / "asm.npz", allow_pickle=True)
        sj = json.loads((ssrc / "sym.json").read_text())
        R, t, alpha = np.array(sj["mirror_map"]["R"]), np.array(sj["mirror_map"]["t_mm"]), float(sj["alpha"])
        V7 = V2f.astype(np.float64)
        target = ((V7[mirror] * D_MIRROR * mm) @ R.T + t) / mm
        Vsym = zs["V"].astype(np.float32).copy()
        Vsym[eye_rows] = (V7 + alpha * (target - V7))[eye_rows].astype(np.float32)
        sym_eye_rec = None
        if a.sym_eye is not None:
            pn_ = zs["part_name"].astype(str)
            Fz = zs["F"]
            lid_rows = np.unique(Fz[pn_ == "lid"])
            fixed = np.intersect1d(lid_rows, np.unique(Fz[~np.isin(pn_, ("eye_L", "eye_R", "lid"))]))
            a_eye = np.full(len(eye_rows), a.sym_eye)
            if a.sym_eye_rings > 0:
                Fe = Fz[np.char.startswith(pn_, "eye")]
                Ee = np.sort(np.concatenate([Fe[:, [0, 1]], Fe[:, [1, 2]], Fe[:, [2, 0]]]), 1)
                ue, ce = np.unique(Ee, axis=0, return_counts=True)
                bnd = np.unique(ue[ce == 1])
                nbe = {}
                for u_, v_ in ue:
                    nbe.setdefault(int(u_), []).append(int(v_))
                    nbe.setdefault(int(v_), []).append(int(u_))
                ringe = {int(r): 0 for r in bnd}
                fr = set(ringe)
                k2 = 0
                while fr and k2 < a.sym_eye_rings:
                    k2 += 1
                    nx = set()
                    for r in fr:
                        for q in nbe.get(r, ()):
                            if q not in ringe:
                                ringe[q] = k2
                                nx.add(q)
                    fr = nx
                we = np.array([min(ringe.get(int(r), a.sym_eye_rings), a.sym_eye_rings) / float(a.sym_eye_rings) for r in eye_rows])
                a_eye = alpha + (a.sym_eye - alpha) * we
            Vsym[eye_rows] = (V7[eye_rows] + a_eye[:, None] * (target[eye_rows] - V7[eye_rows])).astype(np.float32)
            Fl = Fz[pn_ == "lid"]
            E_ = np.concatenate([Fl[:, [0, 1]], Fl[:, [1, 2]], Fl[:, [2, 0]]])
            ring = {int(r): 0 for r in fixed}
            front = set(int(r) for r in fixed)
            nb = {}
            for u_, v_ in E_:
                nb.setdefault(int(u_), set()).add(int(v_))
                nb.setdefault(int(v_), set()).add(int(u_))
            k_ = 0
            while front:
                k_ += 1
                nxt = set()
                for r in front:
                    for q in nb.get(r, ()):
                        if q not in ring:
                            ring[q] = k_
                            nxt.add(q)
                front = nxt
            V5s = zs["V"].astype(np.float64)
            tgt5 = ((V5s[mirror] * D_MIRROR * mm) @ R.T + t) / mm
            free_lid = np.setdiff1d(lid_rows, fixed) if not a.sym_eye_no_lid else np.zeros(0, np.int64)
            w_ = np.array([min(ring.get(int(r), 3), 3) / 3.0 for r in free_lid])
            a_lid = a.sym_eye if a.sym_eye_lid_a is None else a.sym_eye_lid_a
            a_row = alpha + (a_lid - alpha) * w_
            Vsym[free_lid] = (V5s[free_lid] + a_row[:, None] * (tgt5[free_lid] - V5s[free_lid])).astype(np.float32)
            mv = np.linalg.norm((Vsym.astype(np.float64) - V5s)[free_lid], axis=1) * mm
            sym_eye_rec = {"A": a.sym_eye, "rings": a.sym_eye_rings, "no_lid": bool(a.sym_eye_no_lid), "lid_A": a_lid,
                           "eye_rows": int(len(eye_rows)), "lid_rows_moved": int(len(free_lid)),
                           "lid_rows_kept_shared_with_the_face": int(len(fixed)),
                           "lid_move_mm_p50_max": [round(float(np.median(mv)), 3), round(float(mv.max()), 3)] if len(mv) else None}
        outs = {k: zs[k] for k in zs.files if k != "V"}
        outs["V"] = Vsym
        np.savez(sdst / "asm.npz", **outs)
        sj2 = dict(sj)
        sj2["eye7"] = {"about": "the symmetrized source's rows; the eyeball rows = its map (alpha, R, t) applied to the deepened "
                               f"rows of {a.tag}/asm/{stem}/asm.npz", "extra_D": a.extra_d}
        if sym_eye_rec is not None:
            sj2["eye7"]["sym_eye"] = sym_eye_rec
        (sdst / "sym.json").write_text(json.dumps(sj2, indent=1))
        shutil.copy2(ssrc / "morphs.npz", sdst / "morphs.npz")
        skin = np.setdiff1d(np.arange(len(V0)), eye_rows)
        if a.sym_eye is not None and not a.sym_eye_no_lid:
            skin = np.setdiff1d(skin, np.setdiff1d(np.unique(zs["F"][zs["part_name"].astype(str) == "lid"]),
                                                   np.unique(zs["F"][~np.isin(zs["part_name"].astype(str), ("eye_L", "eye_R", "lid"))])))
        same5 = bool(np.array_equal(V2f[skin], z["V"][skin]))
        same5s = bool(np.array_equal(Vsym[skin], zs["V"][skin]))
        print(stem, json.dumps({"rows_moved": int(len(moved)), "non_eye_rows_identical": [same5, same5s],
                                "bottom_below_rim_mean_mm": rec["eye7"]["bottom_below_rim_mean_mm"],
                                "extra_push_per_eye": rec["eye7"]["extra_push_per_eye"]}), flush=True)


if __name__ == "__main__":
    main()
