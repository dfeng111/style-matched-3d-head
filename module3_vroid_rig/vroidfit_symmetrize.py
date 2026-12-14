"""Write a symmetrized copy of the fitted, assembled heads.

Every row (skin, ears, neck, mouth, eyeballs) is pulled toward the mirror image of its partner, V' = V + a
(M(V[m]) - V), with M = x -> -x followed by the rigid (Kabsch) alignment of the mirrored face onto the face; a
is the smallest value in steps of 0.01 (0.5 = fully symmetric) that brings the paired-vertex face asymmetry
within AIM (mean and p95, mm). The atlas and its UVs are copied, the iris shells move with the eyeball rows.

Usage: python module3_vroid_rig/vroidfit_symmetrize.py [--tag <tag>] [stems]
Reads outputs/vroidfit/<tag>/, writes outputs/vroidfit/<tag>_sym/ (same layout, plus asm/<stem>/sym.json).
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image
from scipy.spatial import cKDTree

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / _d) for _d in ("module1_perception", "module2_vroid_fitter", "module3_vroid_rig", "module4_skin_bake", "evaluation") if str(Path(__file__).resolve().parents[1] / _d) not in sys.path]
import vroidfit_common as vc  # noqa: E402
from vroidfit_render import subdivide_skin  # noqa: E402

LINE = {"mean_mm": 0.9, "p95_mm": 1.8}
AIM = {"mean_mm": 0.88, "p95_mm": 1.76}
D = np.array([-1.0, 1.0, 1.0])


def kabsch(A, B):
    """Rigid R, t minimising |A R^T + t - B|^2 (Kabsch alignment)."""
    ca, cb = A.mean(0), B.mean(0)
    U, _, Vt = np.linalg.svd((A - ca).T @ (B - cb))
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    return R, cb - ca @ R.T


class Measure:
    """Paired-vertex face asymmetry (mm) on rows in the assembled template's order: rows welded by template
    position, the face rows paired by the mirror index, the mirrored face rigidly aligned onto the face
    (Kabsch); a call returns the residual's mean / p95 / max and the alignment (R, t).
    """

    def __init__(self, T, mirror, mm):
        self.mm = mm
        P0r = T["V"].astype(np.float64) * mm
        _, self.inv = np.unique(np.round(P0r, 4), axis=0, return_inverse=True)
        self.inv = self.inv.reshape(-1)
        self.n = int(self.inv.max()) + 1
        skin = np.isin(T["part"], (0, 4, 5))
        Fw = self.inv[T["F"]]
        self.facev = np.unique(Fw[skin][np.asarray(T["part_name"])[skin] == "face"])
        mw = np.full(self.n, -1)
        mw[self.inv] = self.inv[mirror]
        self.mw = mw
        self.idx = self.facev[mw[self.facev] >= 0]

    def welded(self, V):
        out = np.zeros((self.n, 3))
        cnt = np.zeros(self.n)
        np.add.at(out, self.inv, V * self.mm)
        np.add.at(cnt, self.inv, 1)
        return out / np.maximum(cnt, 1)[:, None]

    def __call__(self, V):
        P = self.welded(V)
        Pm = P[self.mw[self.idx]] * D
        R, t = kabsch(Pm, P[self.idx])
        a = np.linalg.norm(Pm @ R.T + t - P[self.idx], axis=1)
        return {"mean_mm": round(float(a.mean()), 3), "p95_mm": round(float(np.percentile(a, 95)), 3), "max_mm": round(float(a.max()), 3)}, (R, t)


def textured_glbs(V, F, part, uvf, atlas_path, d, pname=None):
    """Write head_textured.glb (the cage) and head_textured_smooth.glb (Loop-subdivided once), vertices split by
    (row, UV). With pname given (the concave eye bowls), NORMAL is written: the skin's smooth over the welded
    rows, the eyes' their socket's forward direction (module3_vroid_rig/vroidfit_bowl.py).
    """
    V2, F2, _, uv2 = subdivide_skin(V, F, part, uvf)
    for name, (Vx, Fx, uvx) in (("head_textured.glb", (V, F, uvf)), ("head_textured_smooth.glb", (V2, F2, uv2))):
        key = np.concatenate([Fx.reshape(-1, 1).astype(np.float64), np.round(uvx.reshape(-1, 2) * 1e6)], 1)
        uq, inv = np.unique(key, axis=0, return_inverse=True)
        vis = trimesh.visual.TextureVisuals(uv=uq[:, 1:] / 1e6, image=Image.open(atlas_path))
        m = trimesh.Trimesh(Vx[uq[:, 0].astype(np.int64)], inv.reshape(Fx.shape), visual=vis, process=False)
        if pname is not None:
            import vroidfit_bowl as vb
            from vroidfit_render import vertex_normals
            m.vertex_normals = vb.eye_normals(vertex_normals(Vx, Fx), V, F, pname)[uq[:, 0].astype(np.int64)]
        m.export(d / name)


def grey_glbs(V, F, part, d, pname=None):
    """Write grey.glb (the cage) and grey_smooth.glb, without the mouth; with NORMAL for the concave
    eye bowls when pname is given.
    """
    V2, F2, P2, _ = subdivide_skin(V, F, part)
    for name, (Vx, Fx) in (("grey.glb", (V, F[part != 3])), ("grey_smooth.glb", (V2, F2[P2 != 3]))):
        used = np.unique(Fx)
        m = trimesh.Trimesh(Vx[used], np.searchsorted(used, Fx), process=False)
        if pname is not None:
            import vroidfit_bowl as vb
            from vroidfit_render import vertex_normals
            Ff = F if Vx is V else F2
            m.vertex_normals = vb.eye_normals(vertex_normals(Vx, Ff), V, F, pname)[used]
        m.export(d / name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stems", nargs="*", default=[vc.stem_of(a) for a in vc.IDS])
    ap.add_argument("--tag", default="final2_f06")
    ap.add_argument("--pin-from", default=None, help="tag of a symmetrized copy whose mirror map and strength (<tag>/asm/<stem>/sym.json) are reused")
    args = ap.parse_args()
    src, dst = vc.OUT / args.tag, vc.OUT / (args.tag + "_sym")
    T = np.load(vc.OUT / "template_asm" / "asm.npz", allow_pickle=True)
    mirror = np.load(vc.OUT / "template_asm" / "mirror_index.npy")
    mm = float(np.load(vc.OUT / "template_full.npz")["H_m"]) * 1000
    meas = Measure(T, mirror, mm)
    summary = {}
    for stem in args.stems:
        stem = vc.stem_of(stem)
        z = np.load(src / "asm" / stem / "asm.npz", allow_pickle=True)
        V = z["V"].astype(np.float64)
        before, (R, t) = meas(V)
        pinned = None
        if args.pin_from:
            pj = json.loads((vc.OUT / args.pin_from / "asm" / stem / "sym.json").read_text())
            Rp, tp = np.array(pj["mirror_map"]["R"], np.float64), np.array(pj["mirror_map"]["t_mm"], np.float64)
            same = bool(np.abs(R - Rp).max() <= 6e-7 and np.abs(t - tp).max() <= 6e-5)
            if not same:
                R, t = Rp, tp
            pinned = {"from": args.pin_from, "alpha": pj["alpha"], "map": "recomputed (agrees with the stored one)" if same else "stored"}
        target = ((V[mirror] * D * mm) @ R.T + t) / mm
        alpha, after, Vs = 0.0, before, V
        if pinned:
            alpha = float(pinned["alpha"])
            Vs = V + alpha * (target - V)
            after = meas(Vs)[0]
        else:
            for a in np.round(np.arange(0.0, 0.5001, 0.01), 2):
                Vs = V + a * (target - V)
                after = meas(Vs)[0]
                alpha = float(a)
                if after["mean_mm"] <= AIM["mean_mm"] and after["p95_mm"] <= AIM["p95_mm"]:
                    break
        mv = np.linalg.norm(Vs - V, axis=1) * mm
        face_rows = np.unique(z["F"][np.asarray(z["part_name"]) == "face"])
        rec = {"stem": stem, "from": str((src / "asm" / stem / "asm.npz").relative_to(vc.ROOT)), "alpha": alpha,
               "line": LINE, "aim": AIM, "asym_face_before": before, "asym_face_after": after,
               "move_mm": {"face_mean": round(float(mv[face_rows].mean()), 3), "face_max": round(float(mv[face_rows].max()), 3),
                           "all_max": round(float(mv.max()), 3)},
               "mirror_map": {"R": np.round(R, 6).tolist(), "t_mm": np.round(t, 4).tolist()}, "pinned": pinned,
               "about": "V' = V + alpha (M(V[mirror]) - V); M = reflect x, then the rigid alignment of the mirrored face onto "
                        "the face (Kabsch, the check's own); atlas not re-baked; iris shells moved with the eyeballs; "
                        "expressions re-derived by module3_vroid_rig/vroidfit_morphs.py on these rows"}
        da = dst / "asm" / stem
        da.mkdir(parents=True, exist_ok=True)
        np.savez(da / "asm.npz", **{k: z[k] for k in z.files if k != "V"}, V=Vs.astype(np.float32))
        (da / "sym.json").write_text(json.dumps(rec, indent=1))
        bowl_pn = z["part_name"] if "eye_surface" in z.files else None
        if bowl_pn is not None:
            grey_glbs(Vs, z["F"], z["part"], da, bowl_pn)
        else:
            keep = z["part"] != 3
            m = trimesh.Trimesh(Vs, z["F"][keep], process=False)
            m.remove_unreferenced_vertices()
            m.export(da / "grey.glb")
            V2, F2, P2, _ = subdivide_skin(Vs, z["F"], z["part"])
            m = trimesh.Trimesh(V2, F2[P2 != 3], process=False)
            m.remove_unreferenced_vertices()
            m.export(da / "grey_smooth.glb")
        ts, td = src / "tex" / stem, dst / "tex" / stem
        td.mkdir(parents=True, exist_ok=True)
        for f in ("atlas.png", "atlas_uv.npz", "atlas_sclera.png", "iris.png", "texture.json", "gaze.json"):
            if (ts / f).exists():
                shutil.copy2(ts / f, td / f)
        if (ts / "gaze.npz").exists():
            gz = dict(np.load(ts / "gaze.npz"))
            ball = np.nonzero(z["part"] == 1)[0]
            ball = np.unique(z["F"][ball])
            dd, jj = cKDTree(V[ball]).query(gz["V"].astype(np.float64), k=8)
            w = 1.0 / np.maximum(dd, 1e-9) ** 2
            disp = (w[..., None] * (Vs - V)[ball][jj]).sum(1) / w.sum(1, keepdims=True)
            gz["V"] = (gz["V"].astype(np.float64) + disp).astype(gz["V"].dtype)
            if bowl_pn is not None:
                import vroidfit_bowl as vb
                from vroidfit_gaze import GAZE, lift_shell
                Pr = gz["V"].astype(np.float64)
                Fg = gz["F"]
                sv = np.where(Pr[:, 0] < 0, -1, 1)
                tg = {g: Pr + gz[g].astype(np.float64) for g in GAZE if g in gz}
                for s in (-1, 1):
                    es = vb.EyeSurface(Vs, z["F"], z["part_name"], s)
                    fs = Fg[(sv[Fg] == s).all(1)]
                    Pr, _ = lift_shell(Pr, fs, es)
                    for g in tg:
                        tg[g], _ = lift_shell(tg[g], fs, es)
                for g in tg:
                    gz[g] = (tg[g] - Pr).astype(gz[g].dtype)
                gz["V"] = Pr.astype(gz["V"].dtype)
            np.savez(td / "gaze.npz", **gz)
        uvf = np.load(td / "atlas_uv.npz")["uv_faces"].astype(np.float64)
        textured_glbs(Vs, z["F"], z["part"], uvf, td / "atlas.png", td, bowl_pn)
        summary[stem] = {k: rec[k] for k in ("alpha", "asym_face_before", "asym_face_after", "move_mm")}
        print(stem, json.dumps(summary[stem]), flush=True)
    (dst / "sym_summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
