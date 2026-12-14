"""Move the lip slit of an assembled head onto the drawn mouth line.

The slit (the loop of rows shared by the face skin and the mouth cavity) moves along the drawing camera's up
axis so that its middle lies on the drawn line's centre, left-right symmetric between its corners; face and
cavity rows follow in full within R0_MM of the slit, fading by a smoothstep to 0 at R_MM. The expression
targets are moved by the same field.

Usage: python module3_vroid_rig/vroidfit_mouth_slit.py --asm-in <tag>/asm --m3-dir <tag>/m3
       --asm-out <tag2>/asm <stem>
Writes <asm-out>/<stem>/asm.npz, morphs.npz, asm.json (the input's plus mouth_slit) and mouth_slit.json.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / _d) for _d in ("module1_perception", "module2_vroid_fitter", "module3_vroid_rig", "module4_skin_bake", "evaluation") if str(Path(__file__).resolve().parents[1] / _d) not in sys.path]
import vroidfit_common as vc  # noqa: E402
import vroidfit_lines as vl  # noqa: E402
from vroidfit_tex_util import pose_tensors, project_np  # noqa: E402

R_MM = 12.0
R0_MM = 2.0
MAX_MM = 2.0
BAND_UP = 8.0
H_MM = 243.2


def slit_loop(F, part):
    def edges(Fx):
        return {tuple(sorted(e)) for f in Fx for e in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0]))}
    shared = sorted(edges(F[part == 0]) & edges(F[part == 3]))
    return vc.ordered_loop(None, np.array(shared))


def drawn_line(stem, slit_xy):
    """The drawn mouth line's centre per crop column (x, y), within the slit's x range and a band above it."""
    C = vl.clean_drawing(stem, need=("ink_a",))
    U = vl.U
    xa, xb = slit_xy[:, 0].min() - 2, slit_xy[:, 0].max() + 2
    ya, yb = slit_xy[:, 1].min() - BAND_UP, slit_xy[:, 1].max() + 1.0
    r0, r1 = int(np.floor((ya + 0.5) * U - 0.5)), int(np.ceil((yb + 0.5) * U - 0.5))
    c0, c1 = int(np.floor((xa + 0.5) * U - 0.5)), int(np.ceil((xb + 0.5) * U - 0.5))
    a = C["ink_a"][r0:r1 + 1, c0:c1 + 1].astype(np.float64)
    a = np.where(a > 0.2, a, 0.0)
    ys = (np.arange(r0, r1 + 1) + 0.5) / U - 0.5
    xs = (np.arange(c0, c1 + 1) + 0.5) / U - 0.5
    w = a.sum(0)
    ok = w > 0.5
    cy = (a * ys[:, None]).sum(0)[ok] / w[ok]
    return np.stack([xs[ok], cy], 1)


def run(stem, asm_in, m3_dir, asm_out):
    z = np.load(Path(asm_in) / stem / "asm.npz", allow_pickle=True)
    V, F, part = z["V"].astype(np.float64), z["F"], z["part"]
    pose = pose_tensors(json.loads((Path(m3_dir) / stem / "params.json").read_text()))
    loop = slit_loop(F, part)
    xy, _ = project_np(V[loop], pose)
    line = drawn_line(stem, xy)
    ly = np.interp(xy[:, 0], line[:, 0], line[:, 1])
    n = len(loop)
    i0, i1 = int(np.argmin(xy[:, 0])), int(np.argmax(xy[:, 0]))
    arc_a = [(i0 + k) % n for k in range((i1 - i0) % n + 1)]
    arc_b = [(i1 + k) % n for k in range((i0 - i1) % n + 1)]
    mid = xy[:, 1].copy()
    for own, other in ((arc_a, arc_b), (arc_b, arc_a)):
        o = np.array(other)
        order = np.argsort(xy[o, 0])
        for k in own:
            mid[k] = 0.5 * (xy[k, 1] + np.interp(xy[k, 0], xy[o[order], 0], xy[o[order], 1]))
    dy = mid - ly
    xl, xr = xy[i0, 0], xy[i1, 0]
    dy_sym = dy.copy()
    for own in (arc_a, arc_b):
        o = np.array(own)
        order = np.argsort(xy[o, 0])
        for k in own:
            dy_sym[k] = 0.5 * (dy[k] + np.interp(xl + xr - xy[k, 0], xy[o[order], 0], dy[o[order]]))
    s = float(pose["s"])
    up = np.asarray(pose["R"], np.float64)[1]
    up /= np.linalg.norm(up)
    assert np.abs(dy_sym / s).max() * H_MM <= MAX_MM + 1e-9, "the slit would move more than %.1f mm" % MAX_MM
    used = np.unique(F[np.isin(part, (0, 3))])
    P = V[loop]
    AB = np.roll(P, -1, 0) - P
    coef = np.polyfit(xy[:, 0], dy_sym, 4)

    def field(X):
        """The move at points X, relative to the slit at rest: up * dy(projected x) / s,
        faded by the 3-D distance to the slit.
        """
        t = np.clip(np.einsum("nmk,mk->nm", X[:, None] - P[None], AB) / np.maximum((AB ** 2).sum(1), 1e-30)[None], 0, 1)
        dmm = np.linalg.norm(X[:, None] - (P[None] + t[..., None] * AB[None]), axis=2).min(1) * H_MM
        xv, _ = project_np(X, pose)
        u = np.clip((R_MM - dmm) / (R_MM - R0_MM), 0.0, 1.0)
        return ((u * u * (3 - 2 * u)) * np.polyval(coef, np.clip(xv[:, 0], xl, xr)) / s)[:, None] * up[None]

    D = np.zeros_like(V)
    D[used] = field(V[used])
    Dmm = np.linalg.norm(D, axis=1) * H_MM
    assert Dmm.max() <= MAX_MM + 1e-6, "a row would move %.2f mm" % Dmm.max()
    V2 = V + D
    def fnorm(Vx):
        n_ = np.cross(Vx[F[:, 1]] - Vx[F[:, 0]], Vx[F[:, 2]] - Vx[F[:, 0]])
        return n_ / np.maximum(np.linalg.norm(n_, axis=1, keepdims=True), 1e-30)
    moved_f = (Dmm[F] > 1e-9).any(1)
    flips = int(((fnorm(V) * fnorm(V2)).sum(1)[moved_f] < 0.5).sum())
    xy2, _ = project_np(V2[loop], pose)
    mid2 = xy2[:, 1].copy()
    for own, other in ((arc_a, arc_b), (arc_b, arc_a)):
        o = np.array(other)
        order = np.argsort(xy2[o, 0])
        for k in own:
            mid2[k] = 0.5 * (xy2[k, 1] + np.interp(xy2[k, 0], xy2[o[order], 0], xy2[o[order], 1]))
    res = mid2 - np.interp(xy2[:, 0], line[:, 0], line[:, 1])
    left = xy2[:, 0] < np.median(xy2[:, 0])
    px590 = 0.559 / (0.40)
    rec = {"slit_rows": [int(r) for r in loop], "rows_moved": int((Dmm > 1e-9).sum()), "max_mm": round(float(Dmm.max()), 3),
           "slit_move_mm": {"min": round(float((np.abs(dy_sym) / s * H_MM).min()), 3), "max": round(float((np.abs(dy_sym) / s * H_MM).max()), 3)},
           "fade_mm": {"full_within": R0_MM, "zero_beyond": R_MM}, "faces_turned_over_60deg": flips,
           "parts_moved": sorted(set(z["part_name"].astype(str)[(Dmm[F] > 1e-9).any(1)].tolist())),
           "slit_minus_line_crop_px_before": {"median": round(float(np.median(dy)), 3), "p10": round(float(np.percentile(dy, 10)), 3),
                                              "p90": round(float(np.percentile(dy, 90)), 3)},
           "slit_minus_line_crop_px_after": {"median": round(float(np.median(res)), 3), "p10": round(float(np.percentile(res, 10)), 3),
                                             "p90": round(float(np.percentile(res, 90)), 3),
                                             "image_left_median": round(float(np.median(res[left])), 3), "image_right_median": round(float(np.median(res[~left])), 3)},
           "crop_px_per_590px": round(px590, 3),
           "how": "the slit's middle moved along the drawing camera's up axis onto the drawn line's centre (made left-right "
                  "symmetric between the slit's corners); face and cavity rows take their nearest slit point's move, in full "
                  "within %.0f mm, fading by a smoothstep to 0 at %.0f mm; nothing else moved" % (R0_MM, R_MM)}
    M = np.load(Path(asm_in) / stem / "morphs.npz")
    morphs, changed = {}, {}
    for n in M.files:
        O_ = M[n].astype(np.float64)
        E = V[used] + O_[used]
        fE = field(E)
        O2 = O_.copy()
        chg = (np.abs(fE).sum(1) > 0) | (np.abs(D[used]).sum(1) > 0)
        O2[used[chg]] = E[chg] + fE[chg] - V2[used[chg]]
        morphs[n] = O2.astype(M[n].dtype)
        dd = np.linalg.norm(O2 - O_, axis=1) * H_MM
        changed[n] = round(float(dd.max()), 3)
    rec["expressions_changed_max_mm"] = changed
    rec["expressions"] = ("each target's positions moved by the same field (the rest slit fixed); where an expression moves "
                          "a row away from the slit it takes less of the move")
    out = Path(asm_out) / stem
    out.mkdir(parents=True, exist_ok=True)
    arrs = {k: z[k] for k in z.files}
    arrs["V"] = V2.astype(z["V"].dtype)
    np.savez(out / "asm.npz", **arrs)
    np.savez(out / "morphs.npz", **morphs)
    aj = Path(asm_in) / stem / "asm.json"
    meta = json.loads(aj.read_text()) if aj.exists() else {}
    meta["mouth_slit"] = rec
    (out / "asm.json").write_text(json.dumps(meta, indent=1))
    (out / "mouth_slit.json").write_text(json.dumps(rec, indent=1))
    if (Path(asm_in) / stem / "sym.json").exists():
        shutil.copy2(Path(asm_in) / stem / "sym.json", out / "sym.json")
    print(stem, json.dumps({k: v for k, v in rec.items() if k != "slit_rows"}), flush=True)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stems", nargs="*", default=["AN_A01"])
    ap.add_argument("--asm-in", required=True)
    ap.add_argument("--m3-dir", required=True)
    ap.add_argument("--asm-out", required=True)
    args = ap.parse_args()
    for s in args.stems:
        run(vc.stem_of(s), args.asm_in, args.m3_dir, args.asm_out)


if __name__ == "__main__":
    main()
