"""Write a JSON record of the fitted heads of one tag (per head: files, camera, drawing, morphs; frame and units)
and self-check them against the undeformed VRoid template.
Reads outputs/vroidfit/template_asm/asm.npz (made by `vroidfit_assemble.py --template`) and each
head's asm.npz and params.json.
Writes outputs/vroidfit/template_asm/mirror_index.npy (row -> its left-right mirror row on the template) and
the record (--out, under outputs/vroidfit/).
Checks: identical F / part / uv_faces / row count for the heads and the template; the mirror's residual;
  dihedral angles, relative stretch and symmetry of the visible skin (face + skull + ears + neck).
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / _d) for _d in ("module1_perception", "module2_vroid_fitter", "module3_vroid_rig", "module4_skin_bake", "evaluation") if str(Path(__file__).resolve().parents[1] / _d) not in sys.path]
import vroidfit_common as vc  # noqa: E402

import os  # noqa: E402
TAG = os.environ.get("VROIDFIT_TAG", "final2_f06")
M3_TAG = TAG
OUT_NAME = "qa_handover.json"
OUTD = vc.OUT


def dihedral(V, F):
    """Interior edges of a triangle mesh: (edge, angle between the two face normals in degrees)."""
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-15)
    E = np.sort(np.stack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], 1).reshape(-1, 2), 1)
    fid = np.repeat(np.arange(len(F)), 3)
    order = np.lexsort((E[:, 1], E[:, 0]))
    E, fid = E[order], fid[order]
    same = (E[1:] == E[:-1]).all(1)
    i = np.nonzero(same)[0]
    a, b = fid[i], fid[i + 1]
    ang = np.degrees(np.arccos(np.clip((fn[a] * fn[b]).sum(1), -1, 1)))
    return E[i], ang


def rel_stretch(V0, V1, F):
    """Per triangle, the in-plane deformation gradient template -> head (each triangle in its own 2D frame):
    singular values s1 >= s2. The UVs are the same on both, so s1 / s2 is the texture's relative anisotropic
    stretch and s1 * s2 its relative area change (up to each atlas island's own scale).
    """
    def frame(V):
        e1, e2 = V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]
        n = np.cross(e1, e2)
        u = e1 / np.maximum(np.linalg.norm(e1, axis=1, keepdims=True), 1e-15)
        v = np.cross(n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-15), u)
        return np.stack([np.stack([(e1 * u).sum(1), (e2 * u).sum(1)], 1), np.stack([(e1 * v).sum(1), (e2 * v).sum(1)], 1)], 1), np.linalg.norm(n, axis=1)
    P, a0 = frame(V0)
    Q, _ = frame(V1)
    ok = a0 > 1e-10
    A = Q[ok] @ np.linalg.inv(P[ok])
    s = np.linalg.svd(A, compute_uv=False)
    return s[:, 0], s[:, 1], ok


def symmetry(V, rows, mirror, h_mm):
    """Left-right residual |V_i - mirror(V_m(i))| in mm on the given rows: raw (mirror plane x = 0) and after the
    best plane x = c (the head's own mid-plane, c = mean (x_i + x_m(i)) / 2).
    """
    W = V[mirror[rows]] * np.array([-1.0, 1, 1])
    raw = np.linalg.norm(V[rows] - W, axis=1) * h_mm
    c = float((V[rows, 0] + V[mirror[rows], 0]).mean() / 2)
    W2 = W.copy()
    W2[:, 0] += 2 * c
    al = np.linalg.norm(V[rows] - W2, axis=1) * h_mm
    return {"mid_plane_x_mm": round(c * h_mm, 2), "raw_mean_mm": round(float(raw.mean()), 2), "raw_p95_mm": round(float(np.percentile(raw, 95)), 2),
            "mean_mm": round(float(al.mean()), 2), "p95_mm": round(float(np.percentile(al, 95)), 2), "max_mm": round(float(al.max()), 2)}


def main():
    tdir = OUTD / "template_asm"
    T = np.load(tdir / "asm.npz")
    Vt = T["V"].astype(np.float64)
    full = np.load(OUTD / "template_full.npz")
    H_m = float(full["H_m"])
    tree = cKDTree(Vt)
    dm, mirror = tree.query(Vt * np.array([-1.0, 1, 1]))
    mp = tdir / "mirror_index.npy"
    if not (mp.exists() and np.array_equal(np.load(mp), mirror.astype(np.int64))):
        np.save(mp, mirror.astype(np.int64))
    used = np.unique(T["F"])
    z0 = np.load(OUTD / TAG / "asm" / vc.stem_of(vc.IDS[0]) / "asm.npz")
    eye_rows_doc = "two eyeballs (1106 each: L = side -1 first, then R)"
    if "eye_surface" in z0.files:
        eye_rows_doc = ("two eye surfaces, concave (1106 each: L = side -1 first, then R): the "
                        "eyeball's rows with the front half inside the opening pushed back into a bowl (module3_vroid_rig/vroidfit_bowl.py); "
                        "their normals in the glbs = the socket's forward direction; template_asm keeps the convex balls")
    rec = {"about": "vroidfit heads (tag %s)" % TAG,
           "frame": {"axes": "x = the image right = the character's left, y = up, z = forward (the face looks toward +z)",
                     "units": "head heights: chin (y = -0.5) to the top of VRoid's head incl. its hair cap (y = +0.5) = 1",
                     "to_mm": round(H_m * 1000, 2), "to_m": round(H_m, 5),
                     "origin": "x / z centred on VRoid's head, y = mid head height (outputs/template/head.npz's frame)"},
           "rows": {"count": int(len(Vt)), "0..1452": "outputs/template/head.npz rows (945 skin = face, HairBack cap, skull; then the old eye surface and the mouth)",
                    "1453..1730": "ear and neck rows that are not welded onto head.npz rows",
                    "1731..3942": eye_rows_doc,
                    "3943..": "lid sleeves (part 6, 'lid'): per side two loops behind the rim loop (L first), going back into the socket; asm.npz tube_rows / tube_rim / tube_level",
                    "unused": "the cap's rows and the old eye surface stay in V but no face uses them (part ids: 0 face/skull, 1 eyeball, 3 mouth cavity, 4 ear, 5 neck, 6 lid sleeve)",
                    "visible_skin": "faces with part in (0, 4, 5)",
                    "same_for_all_heads": "rows, faces, parts and per-corner UVs (uv_faces = VRoid's own UVs + the eyeballs' front projection) are identical for the template and the five heads; the atlas UVs (atlas_uv.npz) are packed per head"},
           "mirror_index": {"path": str((tdir / "mirror_index.npy").relative_to(vc.ROOT)),
                            "max_residual_head_heights": round(float(dm[used].max()), 6),
                            "p99_residual": round(float(np.percentile(dm[used], 99)), 6)},
           "camera": {"recipe": "fitted weak-perspective pose into the M0 crop: R = Rz(roll) Ry(yaw) Rx(pitch) with roll = -pose_deg.roll, "
                                "yaw = pose_deg.yaw, pitch = pose_deg.pitch (radians; src/m3_fit_face.rotation); Vc = V R^T; crop_xy = (Vc.x * s + tx, "
                                "-Vc.y * s + ty) with s = scale_px_per_unit, (tx, ty) = translation_px; 590-px picture xy = crop_xy / out_to_orig_scale + crop_box[0:2] "
                                "(outputs/m0/AN_A0x.json); code: src/m4_eyes.project_np + scripts/vroidfit_common.to_src"},
           "heads": {}, "checks": {}}
    ok_all = True
    for a in vc.IDS:
        stem = vc.stem_of(a)
        d_asm = OUTD / TAG / "asm" / stem
        d_tex = OUTD / TAG / "tex" / stem
        z = np.load(d_asm / "asm.npz")
        same = {k: bool(np.array_equal(z[k], T[k])) for k in ("F", "part", "uv_faces")}
        same["rows"] = bool(len(z["V"]) == len(Vt))
        ok_all &= all(same.values())
        params = json.loads((OUTD / M3_TAG / "m3" / stem / "params.json").read_text())
        F = z["F"][np.isin(z["part"], (0, 4, 5))]
        E1, a1 = dihedral(z["V"].astype(np.float64), F)
        E0, a0 = dihedral(Vt, F)
        assert np.array_equal(E1, E0)
        grow = a1 - a0
        s1, s2, ok = rel_stretch(Vt, z["V"].astype(np.float64), F)
        aniso, area = s1 / np.maximum(s2, 1e-12), s1 * s2
        face_rows = np.unique(z["F"][z["part"] == 0])
        face_rows = face_rows[(Vt[face_rows, 2] > 0.0)]
        skin_rows = np.unique(F)
        rec["heads"][a] = {
            "asm": str((d_asm / "asm.npz").relative_to(vc.ROOT)),
            "atlas": str((d_tex / "atlas.png").relative_to(vc.ROOT)), "atlas_uv": str((d_tex / "atlas_uv.npz").relative_to(vc.ROOT)),
            "atlas_uv_note": "atlas_uv.npz: uv_faces (n_faces, 3, 2) in asm.npz's face order, v up (row = (1 - v) * (res - 1))",
            "with_gaze": {"atlas_sclera": str((d_tex / "atlas_sclera.png").relative_to(vc.ROOT)), "iris": str((d_tex / "iris.png").relative_to(vc.ROOT)),
                          "iris_shells": str((d_tex / "gaze.npz").relative_to(vc.ROOT))},
            "morphs": {"expressions": str((d_asm / "morphs.npz").relative_to(vc.ROOT)) + " (13 VRoid presets, offsets per asm row, same units)",
                       "glb": str((d_tex / "head_morphs.glb").relative_to(vc.ROOT)) + " (metres; head Loop-subdivided once and split along UV seams; 13 expressions + LookLeft/Right/Up/Down on the iris shells)"},
            "camera": {"params": str((OUTD / M3_TAG / "m3" / stem / "params.json").relative_to(vc.ROOT)), "pose_deg": params["pose_deg"],
                       "scale_px_per_unit": params["scale_px_per_unit"], "translation_px": params["translation_px"],
                       "m0": str((vc.M0 / f"{stem}.json").relative_to(vc.ROOT))},
            "drawing": "data/anime_benchmark/refs_anime/%s.png" % a, "marks": "data/anime_benchmark/marks_anime/%s_marks.json" % a,
            "identical_to_template": same,
            "self_check_dihedral_deg": {"template_p95": round(float(np.percentile(a0, 95)), 2), "head_p95": round(float(np.percentile(a1, 95)), 2),
                                        "growth_p95": round(float(np.percentile(grow, 95)), 2), "growth_p99": round(float(np.percentile(grow, 99)), 2),
                                        "growth_max": round(float(grow.max()), 2), "edges_growth_over_15": int((grow > 15).sum()),
                                        "edges_growth_over_20": int((grow > 20).sum()), "edges": int(len(grow))},
            "self_check_rel_stretch": {"faces": int(ok.sum()), "aniso_p95": round(float(np.percentile(aniso, 95)), 3), "aniso_p99": round(float(np.percentile(aniso, 99)), 3),
                                       "aniso_max": round(float(aniso.max()), 3), "faces_aniso_over_1.5": int((aniso > 1.5).sum()), "faces_aniso_over_2": int((aniso > 2).sum()),
                                       "area_ratio_p1": round(float(np.percentile(area, 1)), 3), "area_ratio_p99": round(float(np.percentile(area, 99)), 3),
                                       "area_ratio_min": round(float(area.min()), 3), "area_ratio_max": round(float(area.max()), 3)},
            "self_check_symmetry": {"front_half_rows": symmetry(z["V"].astype(np.float64), face_rows, mirror, H_m * 1000),
                                    "visible_skin_rows": symmetry(z["V"].astype(np.float64), skin_rows, mirror, H_m * 1000)}}
        h = rec["heads"][a]
        print(a, same, h["self_check_dihedral_deg"], h["self_check_rel_stretch"], h["self_check_symmetry"], flush=True)
    rec["checks"]["all_identical_topology"] = bool(ok_all)
    Fs = T["F"][np.isin(T["part"], (0, 4, 5))]
    rec["checks"]["template_symmetry"] = symmetry(Vt, np.unique(Fs), mirror, H_m * 1000)
    (OUTD / OUT_NAME).write_text(json.dumps(rec, indent=1, ensure_ascii=False))
    print("mirror residual max", rec["mirror_index"]["max_residual_head_heights"], "p99", rec["mirror_index"]["p99_residual"])
    print("saved", OUTD / OUT_NAME)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default=TAG, help="tag of the heads (outputs/vroidfit/<tag>/asm, tex)")
    ap.add_argument("--m3-tag", default=None, help="tag of the fit holding params.json (default: --tag)")
    ap.add_argument("--out", default=OUT_NAME, help="file name of the record under outputs/vroidfit/")
    a = ap.parse_args()
    TAG, M3_TAG, OUT_NAME = a.tag, a.m3_tag or a.tag, a.out
    main()
