"""Build VRoid's eyeline, eyelash and (with --brow) brow sheets on the fitted head and bake the drawing's ink
onto them. Each sheet vertex is bound to VRoid's face skin, placed at VRoid's own height and kept in front of
the skin; the morph targets are VRoid's sheet motion riding the head's eye rims.
The eye ink is split between the sheets (ink_classes) and projected onto them
through the drawing's camera (bake7).
Writes <out>/<stem>/: layers.npz, layers.json, layers_bake.json, eyeline.png, eyelash.png, brow.png,
  layer_cover.npy, ink_classes.png.
Usage: python module3_vroid_rig/vroidfit_layers7.py --asm-dir <tag>/asm --m3-dir <tag>/m3 --out <tag>/layers [--brow] [--no-bake] <stem>
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.spatial import cKDTree

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / _d) for _d in ("module1_perception", "module2_vroid_fitter", "module3_vroid_rig", "module4_skin_bake", "evaluation") if str(Path(__file__).resolve().parents[1] / _d) not in sys.path]
import vroidfit_common as vc  # noqa: E402
import vroidfit_layers as L6  # noqa: E402

H_MM = 243.2
GAP = 0.3 / H_MM
EXPR = L6.EXPR
RIM_SMOOTH_DEG = 3
RIM_FIT = "cubic"
RIM_SMOOTH_ROWS = 1.0
LASH_ROOT_FOLLOW = None
SYM_SHEETS = ()
TEX = (4096, 1024)
CREASE_MIN_PX = 10.0
BAND_MAX_PX = 25.0
FACE_CLASSES = (1, 2, 3, 4, 5, 10, 11, 12, 13)
ROOT_PX = 1.5
ROOT_A = 0.9
INK7 = False
LASH_MIN_PX = 4.0
LASH_DARK = 0.45
LASH_HEAD_TOL_MM = 0.3
CREASE_ON = "eyeline"
CREASE_SMOOTH_PX = None
CREASE_TIP_PX = 3.0
CREASE_OPEN_PX = None
OPEN_FINE = False
EDGE_OPAQUE_PX = 1.5
INNER_SKIN_MAX_PX = 6.0
BROW_SMOOTH_DRAW_PX = 2.0
BROW_TIP_DRAW_PX = 3.0
BROW_DROP_DRAWN = False
BROW_TIP_SHAPE = "linear"
BAND_MARGIN_PX = 1.0
OCC_MM = 0.10
LINE_OCC7_MM = 0.25
LASH_STROKE = False
STROKE_EXT_MAX_TX = 400
STROKE_MIN_HW_TX = 0.6
STROKE_TURN_DEG_PER_TX = 0.3
STROKE_ROOT_TAPER = 0.6
STROKE_HEAD_BEHIND_MM = 0.5
STROKE_FIT_RMS_TX = 3.0
STROKE_TIP_POINT = 2.5
STROKE_ROOT_MAX_X_TIP = 1.5
STROKE_DRAWN = False
STROKE_DRAWN_NEIGH_TX = 6
STROKE_DRAWN_ROOT_MAX_X_TIP = 0.8
LASH_SKIN_HALO_PX = 0.0
INK_MIN_DROP = None
INK_CORE_PX = 1.5
COVER_INSIDE_PX = 0.0
BROW_MIN_DROP_REL = None
LASH_ALPHA_CLEAN = False
LOW_WHOLE = False
EDGE_OPAQUE_UPPER_PX = None
SYM_PUSH_SHEETS = ()
COVER_ITERS = 4
SYM_VIEW_PUSH = False
SYM_COVER_ROUNDS = 1
REBUILD_CLOSE = False
SHRINK_TAIL = None
LASH_RIGID = None
LASH_FAN_CLEAR_MM = 0.3
LASH_FAN_CLEAR_ALL = False
LASH_FAN_SHIFT = None
LASH_FAN_ATTACH = False
LASH_FAN_INNER = "rigid"
LASH_FAN_BAND_S = None
LASH_FAN_ROOT_W = 10.0
LASH_FAN = None
TAIL_LOWER = False
TAIL_ROT_AT = None
TAIL_S0 = None
TUCK_LOWER = False
UNMIX_RING = False
UNMIX_UPPER = False
UNMIX_BAND = False
UNFOLD_SHEET = False
LASH_FOLLOW_COVER = False
BAND_COVER_SMOOTH = False
BAND_COVER = False
HEAD_CLEAR_MM = 0.05
VIEW_PUSH = ("eyeline",)
VIEW_CLEAR_MM = 0.08
VIEW_PUSH_MAX_MM = 1.0
VIEW_INK_GROW_PX = 2.0
VIEW_PUSH_REST_MM = None
SKIN_BIND = None
SMOOTH_PUSH = False
BROW_EYE_GAP = None
CREASE_FOLLOW_PX = None
INNER_LASH_TO_LINE = None
BROW_DELTA_SMOOTH = 3

def closest_dist(X, P, F, k=48):
    """Distance of each point of X to the triangle surface (P, F), exact among the k nearest centroids."""
    cen = P[F].mean(1)
    _, cand = cKDTree(cen).query(X, k=min(k, len(F)))
    best = np.full(len(X), np.inf)
    for j in range(cand.shape[1]):
        tri = P[F[cand[:, j]]]
        bb = L6.closest_on_triangles(X, tri[:, 0], tri[:, 1], tri[:, 2])
        d = np.linalg.norm(X - (bb[:, :, None] * tri).sum(1), axis=1)
        best = np.minimum(best, d)
    return best


def vroid_reference(vro):
    """VRoid's own vertex distances to its face skin (mm) per eye sheet, the vertices in sheet order."""
    P, sF = vro["P"], vro["skin_F"]
    return {nm: closest_dist(P[np.unique(vro[nm + "_F"])], P, sF) * H_MM for nm in ("eyeline", "eyelash")}


def _arc_frac(P):
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    return np.concatenate([[0.0], np.cumsum(seg)]) / max(seg.sum(), 1e-30)


def rim_offsets7(Xt, Dt, Vt, Dt_rim, Vf, Df_rim, upper_only, bd, Fs, names):
    """VRoid's sheet motion riding the head's eye rims: a sheet vertex at arc fraction s of VRoid's rest
    rim (the upper arc if upper_only, else the nearer arc) moves by the head's rim displacement at s
    plus VRoid's offset relative to its own rim there. Returns ({expression: offsets}, mask of
    vertices bound inside a skin triangle).
    """
    side = np.where(Xt[:, 0] < 0, -1, 1)
    plan = []
    for sd in (-1, 1):
        ids = np.nonzero(side == sd)[0]
        if len(ids) == 0:
            continue
        up, lo = L6.rim_arcs(Vt, sd)
        arcs = [up] if upper_only else [up, lo]
        best = None
        for k, arc in enumerate(arcs):
            i, t, d = L6._closest_on_polyline(Xt[ids], Vt[arc])
            seg = np.linalg.norm(np.diff(Vt[arc], axis=0), axis=1)
            cum = np.concatenate([[0.0], np.cumsum(seg)])
            s = (cum[i] + t * seg[i]) / cum[-1]
            if best is None:
                best = (np.zeros(len(ids), int), s, d)
            else:
                m = d < best[2]
                best[0][m], best[1][m], best[2][m] = k, s[m], d[m]
        for k, arc in enumerate(arcs):
            m = best[0] == k
            plan.append((ids[m], arc, best[1][m]))
    over_skin = np.abs(bd["coef"][:, :2]).sum(1) < 1e-6
    out = {}
    for n in names:
        D = Dt[n].astype(np.float64).copy()
        for ids, arc, s in plan:
            for V0, Dr, sign in ((Vf, Df_rim[n], 1.0), (Vt, Dt_rim[n], -1.0)):
                sk = _arc_frac(V0[arc])
                if RIM_FIT in ("pchip", "pchip_s"):
                    from scipy.interpolate import PchipInterpolator
                    from scipy.ndimage import gaussian_filter1d
                    Y = Dr[arc].astype(np.float64)
                    if RIM_FIT == "pchip_s":
                        Ys = gaussian_filter1d(Y, RIM_SMOOTH_ROWS, axis=0, mode="nearest")
                        Ys[0], Ys[-1] = Y[0], Y[-1]
                        Y = Ys
                    D[ids] += sign * PchipInterpolator(sk, Y, axis=0, extrapolate=True)(np.clip(s, 0.0, 1.0))
                else:
                    coef = np.polynomial.polynomial.polyfit(sk, Dr[arc], RIM_SMOOTH_DEG)
                    D[ids] += sign * np.polynomial.polynomial.polyval(s, coef).T
        out[n] = D
    return out, over_skin


D_MIRROR = np.array([-1.0, 1.0, 1.0])


def sym_sheet(Vl, Vpre, X, mirror_map):
    """Make a symmetrized head's sheet mirror-symmetric: each vertex is paired with its mirror
    partner in VRoid's sheet (X, x -> -x, nearest); per pair the pre-stretch positions Vpre are
    averaged over both sides and the larger stretch move (Vl - Vpre) is given to both through the
    head's mirror map. Returns (positions, record).
    """
    R, t = np.asarray(mirror_map["R"], np.float64), np.asarray(mirror_map["t_mm"], np.float64)

    def m_pt(P):
        return ((P * D_MIRROR * H_MM) @ R.T + t) / H_MM

    def m_vec(d):
        return (d * D_MIRROR) @ R.T
    dd, j = cKDTree(X).query(X * D_MIRROR)
    d = Vl - Vpre
    out = Vl.copy()
    done = np.zeros(len(X), bool)
    moved_by = []
    for i in range(len(X)):
        if done[i]:
            continue
        k = int(j[i])
        if k == i:
            done[i] = True
            continue
        base = 0.5 * (Vpre[i] + m_pt(Vpre[k][None])[0])
        dk = m_vec(d[k][None])[0]
        dsel = d[i] if np.linalg.norm(d[i]) >= np.linalg.norm(dk) else dk
        out[i] = base + dsel
        out[k] = m_pt(out[i][None])[0]
        moved_by += [np.linalg.norm(out[i] - Vl[i]), np.linalg.norm(out[k] - Vl[k])]
        done[i] = done[k] = True
    mb = np.array(moved_by) * H_MM if moved_by else np.zeros(1)
    return out, {"pairs": int(len(moved_by) // 2), "pairing_distance_max_mm": round(float(dd.max()) * H_MM, 4),
                 "vertices_moved_mm_p50_p95_max": [round(float(np.percentile(mb, p)), 3) for p in (50, 95)] + [round(float(mb.max()), 3)]}


def closest_tri_bary(P, V, F, k=16):
    """The closest point on the triangles (V, F) for each point of P: returns the triangle's row in F, its
    barycentrics and the distance.
    """
    cen = V[F].mean(1)
    _, cand = cKDTree(cen).query(P, k=min(k, len(F)))
    best = np.full(len(P), np.inf)
    t_b = np.zeros(len(P), np.int64)
    b_b = np.zeros((len(P), 3))
    for j in range(cand.shape[1]):
        tri = V[F[cand[:, j]]]
        bb = L6.closest_on_triangles(P, tri[:, 0], tri[:, 1], tri[:, 2])
        d = np.linalg.norm(P - (bb[:, :, None] * tri).sum(1), axis=1)
        m = d < best
        best[m], t_b[m], b_b[m] = d[m], cand[m, j], bb[m]
    return t_b, b_b, best


def rim_roots(Xt, Vt, Vf, upper_only):
    """The root of each sheet vertex on the fitted head's rest rim: the point at the arc-length
    fraction s at which the vertex sits on VRoid's rest rim (the upper arc if upper_only, else the
    nearer arc), as rim_offsets7 attaches it.
    """
    side = np.where(Xt[:, 0] < 0, -1, 1)
    out = np.zeros_like(Xt)
    for sd in (-1, 1):
        ids = np.nonzero(side == sd)[0]
        if len(ids) == 0:
            continue
        up, lo = L6.rim_arcs(Vt, sd)
        arcs = [up] if upper_only else [up, lo]
        best = None
        for k_, arc in enumerate(arcs):
            i, t, d = L6._closest_on_polyline(Xt[ids], Vt[arc])
            seg = np.linalg.norm(np.diff(Vt[arc], axis=0), axis=1)
            cum = np.concatenate([[0.0], np.cumsum(seg)])
            s = (cum[i] + t * seg[i]) / cum[-1]
            if best is None:
                best = (np.zeros(len(ids), int), s, d)
            else:
                m = d < best[2]
                best[0][m], best[1][m], best[2][m] = k_, s[m], d[m]
        for k_, arc in enumerate(arcs):
            m = best[0] == k_
            P = Vf[arc]
            seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
            cum = np.concatenate([[0.0], np.cumsum(seg)]) / max(seg.sum(), 1e-30)
            out[ids[m]] = np.stack([np.interp(best[1][m], cum, P[:, c]) for c in range(3)], 1)
    return out


def skin_bind_offsets(X, Vs, Fsel, Vexp, roots=None):
    """Sheet offsets following the head's skin: each vertex of X (or its root in roots) is bound to
    the closest point of the smoothed face skin (Vs, Fsel); per expression in Vexp the point is
    rebuilt on the deformed triangle and the offset from it turned by the triangle's rotation.
    Returns ({name: offsets}, binding distances).
    """
    P = X if roots is None else roots
    t, b, dist = closest_tri_bary(P, Vs, Fsel)

    def frame(Vv):
        A, B, C = Vv[Fsel[t, 0]], Vv[Fsel[t, 1]], Vv[Fsel[t, 2]]
        e1, e2 = B - A, C - A
        n = np.cross(e1, e2)
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
        q = b[:, :1] * A + b[:, 1:2] * B + b[:, 2:3] * C
        return q, np.stack([e1, e2, n], 2)
    q0, M0 = frame(Vs)
    M0i = np.linalg.inv(M0)
    rel = X - q0
    out = {}
    for name, Vv in Vexp.items():
        q1, M1 = frame(Vv)
        A = M1 @ M0i
        U_, _, Vt_ = np.linalg.svd(A)
        R = U_ @ Vt_
        flip = np.linalg.det(R) < 0
        if flip.any():
            U_[flip, :, 2] *= -1
            R[flip] = U_[flip] @ Vt_[flip]
        out[name] = q1 + np.einsum("nij,nj->ni", R, rel) - X
    return out, dist


def push_out(Xl, D, V1, Fskin, gap=GAP, k=16, F=None):
    """Keep the sheet (Xl + D) in front of the skin triangles (V1, Fskin): a vertex whose closest skin point lies
    inside a triangle and that is less than `gap` in front of it along the triangle's normal is pushed out to
    `gap`. Returns the offsets, the number of vertices pushed and the largest push (mm).
    """
    X = Xl + D
    cen = V1[Fskin].mean(1)
    _, cand = cKDTree(cen).query(X, k=min(k, len(Fskin)))
    best = np.full(len(X), np.inf)
    q_b = np.zeros_like(X)
    n_b = np.zeros_like(X)
    inner = np.zeros(len(X), bool)
    for j in range(cand.shape[1]):
        tri = V1[Fskin[cand[:, j]]]
        bb = L6.closest_on_triangles(X, tri[:, 0], tri[:, 1], tri[:, 2])
        q = (bb[:, :, None] * tri).sum(1)
        d = np.linalg.norm(X - q, axis=1)
        m = d < best
        nn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        nn /= np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-30)
        best[m], q_b[m], n_b[m] = d[m], q[m], nn[m]
        inner[m] = (bb[m] > 1e-6).all(1)
    s = ((X - q_b) * n_b).sum(1)
    push = np.where(inner, np.maximum(gap - s, 0.0), 0.0)
    if SMOOTH_PUSH and F is not None and push.any():
        push = ring_max_mean(push, F)
    return D + push[:, None] * n_b, int((push > 0).sum()), float(push.max() * H_MM) if len(push) else 0.0


def brow_drop_filter(src, bald, U, rel):
    """Keep the brow source's pixels whose unmixed colour is at least rel x the brow's own darkness (p75 over its
    solid pixels) darker than the bald skin under them, with 1.5 crop px of soft edge; the other pixels get no
    brow. Returns (source, record).
    """
    LWf = np.array([0.299, 0.587, 0.114], np.float32)
    a, c = src["a"], src["c"]
    drop = bald @ LWf - c.astype(np.float32) @ LWf
    if BROW_DROP_DRAWN:
        drop = drop * a
    solid = a > 0.5
    if solid.sum() < 10 * U * U:
        return src, {"skipped": "no solid brow"}
    dref = float(np.percentile(drop[solid], 75))
    core = (a > 0.02) & (drop >= rel * dref)
    keep = core | (ndimage.binary_dilation(core, iterations=int(round(1.5 * U))) & (a > 0.02))
    rec = {"brow_drop_p75": round(dref, 3), "threshold": round(rel * dref, 3),
           "removed_px_at_crop": round(float(((a > 0.25) & ~keep).sum()) / U / U, 1),
           "kept_px_at_crop": round(float(((a > 0.25) & keep).sum()) / U / U, 1)}
    return dict(src, a=np.where(keep, a, 0.0).astype(a.dtype)), rec


def smooth_brow(src, U, bald=None, px_crop=1.0):
    """Redraw each brow of the source as a smooth band in the drawn colour (the ink over bald, if
    given): loose specks are removed, the stroke's top and bottom edges are smoothed along the
    brow (Gaussian of BROW_SMOOTH_DRAW_PX drawing px) and its ends taper to a point. px_crop: crop
    px per drawing px. Returns (source, record).
    """
    from scipy.ndimage import gaussian_filter1d
    a, c = src["a"], src["c"]
    m = a > 0.3
    lab, n = ndimage.label(m, structure=np.ones((3, 3)))
    if n == 0:
        return src, {"components": 0}
    sizes = ndimage.sum(m, lab, range(1, n + 1))
    keep = np.isin(lab, 1 + np.nonzero(sizes >= 4 * U * U)[0])
    drawn = c if bald is None else a[..., None] * c + (1.0 - a[..., None]) * bald
    sg = BROW_SMOOTH_DRAW_PX * px_crop * U
    cols = keep.any(0)
    xs_ink = np.nonzero(cols)[0]
    gap_max = 6.0 * px_crop * U
    runs, s0 = [], xs_ink[0]
    for p, q in zip(xs_ink[:-1], xs_ink[1:]):
        if q - p > gap_max:
            runs.append((s0, p))
            s0 = q
    runs.append((s0, xs_ink[-1]))
    a2 = np.zeros(a.shape, np.float32)
    yy = np.arange(a.shape[0], dtype=np.float64)[:, None] + 0.5
    rec = {"components_before": int(n), "dropped_specks": int((sizes < 4 * U * U).sum()), "brows": []}
    for x0, x1 in runs:
        sub = keep[:, x0:x1 + 1].copy()
        rows = np.arange(sub.shape[0], dtype=np.float64)[:, None] + 0.5
        cnt = sub.sum(0).astype(np.float64)
        has0 = cnt > 0
        xi_ = np.arange(sub.shape[1], dtype=np.float64)
        ycen = (sub * rows).sum(0) / np.maximum(cnt, 1.0)
        co = np.polynomial.polynomial.polyfit(xi_[has0], ycen[has0], 3, w=np.sqrt(cnt[has0]))
        cen = np.polynomial.polynomial.polyval(xi_, co)
        th = ndimage.median_filter(np.interp(xi_, xi_[has0], cnt[has0]), size=max(3, int(4 * px_crop * U)))
        th = gaussian_filter1d(th, sg, mode="nearest")
        sub &= np.abs(rows - cen[None]) <= 0.5 * th[None] + px_crop * U
        has = sub.any(0)
        xi = np.arange(sub.shape[1])
        top = np.argmax(sub, 0).astype(np.float64)
        bot = (sub.shape[0] - np.argmax(sub[::-1], 0)).astype(np.float64)
        top = np.interp(xi, xi[has], top[has])
        bot = np.interp(xi, xi[has], bot[has])
        ts = gaussian_filter1d(top, sg, mode="nearest")
        bs = gaussian_filter1d(bot, sg, mode="nearest")
        cm, hw = 0.5 * (ts + bs), 0.5 * (bs - ts)
        dend = np.minimum(xi, xi[-1] - xi).astype(np.float64)
        tt_ = np.clip((dend + 0.5) / (BROW_TIP_DRAW_PX * px_crop * U), 0.0, 1.0)
        hw = hw * (tt_ * (2.0 - tt_) if BROW_TIP_SHAPE == "parabolic" else tt_)
        ts, bs = cm - hw, cm + hw
        cov = np.clip(np.minimum(yy - ts[None], bs[None] - yy) + 0.5, 0.0, 1.0)
        a2[:, x0:x1 + 1] = np.maximum(a2[:, x0:x1 + 1], cov.astype(np.float32))
        rec["brows"].append({"columns": [int(x0), int(x1)], "bridged_columns": int((~has).sum()),
                             "edge_move_4x_px_p95": round(float(np.percentile(np.abs(np.concatenate([ts - top, bs - bot])), 95)), 2)})
    _, (iy, ix) = ndimage.distance_transform_edt(~keep, return_indices=True)
    c2 = np.where(keep[..., None], drawn, drawn[iy, ix]).astype(np.float32)
    out = dict(src)
    out["a"], out["c"] = a2, c2
    rec["smoothing_drawing_px"] = BROW_SMOOTH_DRAW_PX
    rec["colour"] = "drawn (a c + (1 - a) bald)" if bald is not None else "ink at full strength"
    return out, rec


def _footprint_U(V_, F_, pose, H, W, U):
    from vroidfit_tex_util import project_np
    xy, Vc = project_np(V_.astype(np.float32), pose)
    xy = xy.astype(np.float64)
    fn = np.cross(Vc[F_[:, 1]] - Vc[F_[:, 0]], Vc[F_[:, 2]] - Vc[F_[:, 0]])
    nz = fn[:, 2] / np.maximum(np.linalg.norm(fn, axis=1), 1e-12)
    im = Image.new("L", (W * U, H * U), 0)
    dr = ImageDraw.Draw(im)
    P_ = (xy + 0.5) * U - 0.5
    for f in F_[np.abs(nz) > 0.05]:
        dr.polygon([tuple(P_[i]) for i in f], fill=255)
    return np.asarray(im) > 0, P_, Vc.astype(np.float64)


def cover_stretch(Vl, Fl, target, pose, Vh, Fh, H, W, U, iters=4, margin_px=1.5):
    """Stretch a sheet in its plane until its front footprint covers its ink (target: bool mask, 4 x
    crop): per uncovered cluster the boundary vertex nearest its far end is pulled margin_px past it
    (2-D ARAP of the projection), each moved vertex keeping its depth over the head along the view
    ray. Returns (rest positions, record).
    """
    from vroidfit_tex_util import project_np
    xyh, Vch = project_np(Vh.astype(np.float32), pose)
    Dh = _depth_U(xyh.astype(np.float64), Vch[:, 2].astype(np.float64), Fh, H, W, U)
    R = np.asarray(pose["R"], np.float64)
    s_, tx, ty = float(pose["s"]), float(pose["tx"]), float(pose["ty"])
    E = np.sort(np.concatenate([Fl[:, [0, 1]], Fl[:, [1, 2]], Fl[:, [2, 0]]]), 1)
    ue, cnt = np.unique(E, axis=0, return_counts=True)
    bverts = np.unique(ue[cnt == 1])
    rec = {"iterations": [], "pulled_vertices": 0}
    V = Vl.copy()
    for it in range(iters):
        foot, P_, Vc = _footprint_U(V, Fl, pose, H, W, U)
        if COVER_INSIDE_PX > 0:
            foot = ndimage.binary_erosion(foot, iterations=int(round(COVER_INSIDE_PX * U)))
        unc = target & ~foot
        lab, n = ndimage.label(ndimage.binary_dilation(unc, iterations=U), structure=np.ones((3, 3)))
        sizes = ndimage.sum(unc, lab, range(1, n + 1)) / (U * U) if n else np.zeros(0)
        big = [k + 1 for k in range(n) if sizes[k] >= 0.5]
        rec["iterations"].append({"uncovered_px_at_crop": round(float(unc.sum()) / U / U, 1), "clusters": len(big)})
        if not big:
            break
        dF = ndimage.distance_transform_edt(~foot)
        hid, hpos = [], []
        for k in big:
            yy, xx = np.nonzero((lab == k) & unc)
            j = int(np.argmax(dF[yy, xx]))
            far = np.array([xx[j], yy[j]], np.float64)
            b = bverts[int(np.argmin(np.linalg.norm(P_[bverts] - far, axis=1)))]
            d = far - P_[b]
            L_ = np.linalg.norm(d)
            if L_ < 1e-6:
                continue
            hid.append(b)
            hpos.append(far + margin_px * U * d / L_)
        if not hid:
            break
        hid = np.array(hid)
        hpos = np.array(hpos)
        pull = np.linalg.norm(hpos - P_[hid], axis=1)
        dmin = np.min(np.linalg.norm(P_[:, None] - P_[hid][None], axis=2), 1)
        far_fixed = np.nonzero(dmin > 2.5 * pull.max())[0]
        hid_all = np.concatenate([hid, far_fixed])
        hpos_all = np.concatenate([hpos, P_[far_fixed]])
        X3 = np.concatenate([P_, np.zeros((len(P_), 1))], 1)
        Y3 = L6.arap(X3, Fl, hid_all, np.concatenate([hpos_all, np.zeros((len(hpos_all), 1))], 1), X3.copy())
        Y = Y3[:, :2]
        moved = np.nonzero(np.linalg.norm(Y - P_, axis=1) > 1e-3)[0]
        cx0 = np.clip(np.round(P_[moved, 0]).astype(int), 0, W * U - 1)
        cy0 = np.clip(np.round(P_[moved, 1]).astype(int), 0, H * U - 1)
        cx1 = np.clip(np.round(Y[moved, 0]).astype(int), 0, W * U - 1)
        cy1 = np.clip(np.round(Y[moved, 1]).astype(int), 0, H * U - 1)
        dz = Vc[moved, 2] - np.where(np.isfinite(Dh[cy0, cx0]), Dh[cy0, cx0], Vc[moved, 2])
        z1 = np.where(np.isfinite(Dh[cy1, cx1]), Dh[cy1, cx1], Vc[moved, 2] - dz) + dz
        x_c = (((Y[moved, 0] + 0.5) / U - 0.5) - tx) / s_
        y_c = -(((Y[moved, 1] + 0.5) / U - 0.5) - ty) / s_
        V[moved] = np.stack([x_c, y_c, z1], 1) @ R
        rec["pulled_vertices"] += int(len(moved))
        rec["iterations"][-1]["handles"] = int(len(hid))
        rec["iterations"][-1]["largest_pull_crop_px"] = round(float(pull.max()) / U, 2)
    return V, rec


def faces_near(Vh, Fh, X, pose, pad_px=25.0):
    """The head's faces whose projected centroid lies within pad_px crop px of the box of the sheet's projected
    vertices X (one box per side of the face: the two eyes), so that the depth maps raster only those.
    """
    from vroidfit_tex_util import project_np
    xyh, _ = project_np(Vh.astype(np.float32), pose)
    c = xyh[Fh].mean(1)
    xy, _ = project_np(X.astype(np.float32), pose)
    m = np.zeros(len(Fh), bool)
    mid = float(np.median(xy[:, 0]))
    for sel in (xy[:, 0] < mid, xy[:, 0] >= mid):
        if not sel.any():
            continue
        x0, y0 = xy[sel].min(0) - pad_px
        x1, y1 = xy[sel].max(0) + pad_px
        m |= (c[:, 0] > x0) & (c[:, 0] < x1) & (c[:, 1] > y0) & (c[:, 1] < y1)
    return Fh[m]


def head_depth(Vh, Fsel, pose, H, W, U):
    from vroidfit_tex_util import project_np
    xy, Vc = project_np(Vh.astype(np.float32), pose)
    return _depth_U(xy.astype(np.float64), Vc[:, 2].astype(np.float64), Fsel, H, W, U)


def view_need(X, F, Dh, pose, U, clear, ink=None, P0=None):
    """The distance each sheet vertex must move toward the drawing camera along the view ray so that
    its own pixel and every pixel (4 x crop) of every triangle round it lies at least `clear` in
    front of the head's front-most depth Dh. With ink and P0 (rest projection), only pixels whose
    rest location holds the sheet's ink count.
    """
    from vroidfit_tex_util import project_np
    xy, Vc = project_np(X.astype(np.float32), pose)
    P = (xy.astype(np.float64) + 0.5) * U
    z = Vc[:, 2].astype(np.float64)
    H4, W4 = Dh.shape
    cx = np.clip(np.floor(P[:, 0]).astype(int), 0, W4 - 1)
    cy = np.clip(np.floor(P[:, 1]).astype(int), 0, H4 - 1)
    dh = Dh[cy, cx]
    own = np.isfinite(dh)
    if ink is not None:
        own &= ink[np.clip(np.floor(P0[:, 1]).astype(int), 0, H4 - 1), np.clip(np.floor(P0[:, 0]).astype(int), 0, W4 - 1)]
    need = np.where(own, np.maximum(dh + clear - z, 0.0), 0.0)
    for f in F:
        (xa, ya), (xb, yb), (xc, yc) = P[f]
        area = (xb - xa) * (yc - ya) - (yb - ya) * (xc - xa)
        if abs(area) < 1e-9:
            continue
        x0, x1 = max(int(np.floor(min(xa, xb, xc))), 0), min(int(np.ceil(max(xa, xb, xc))), W4 - 1)
        y0, y1 = max(int(np.floor(min(ya, yb, yc))), 0), min(int(np.ceil(max(ya, yb, yc))), H4 - 1)
        if x1 < x0 or y1 < y0:
            continue
        Xg, Yg = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        wa = ((xb - Xg) * (yc - Yg) - (yb - Yg) * (xc - Xg)) / area
        wb = ((Xg - xa) * (yc - ya) - (Yg - ya) * (xc - xa)) / area
        wc = 1 - wa - wb
        dh = Dh[y0:y1 + 1, x0:x1 + 1]
        ok = (wa >= 0) & (wb >= 0) & (wc >= 0) & np.isfinite(dh)
        if ink is not None and ok.any():
            rx = wa * P0[f[0], 0] + wb * P0[f[1], 0] + wc * P0[f[2], 0]
            ry = wa * P0[f[0], 1] + wb * P0[f[1], 1] + wc * P0[f[2], 1]
            ok &= ink[np.clip(np.floor(ry).astype(int), 0, H4 - 1), np.clip(np.floor(rx).astype(int), 0, W4 - 1)]
        if not ok.any():
            continue
        zz = wa * z[f[0]] + wb * z[f[1]] + wc * z[f[2]]
        nd = float((dh[ok] + clear - zz[ok]).max())
        if nd > 0:
            need[f] = np.maximum(need[f], nd)
    return need


def view_push(Vl, D, F, Dh, pose, U, clear=None, ink=None, P0=None, cap=None, pairs=None):
    """Move the sheet (Vl + D) toward the drawing camera, each vertex by its view_need (ink, P0), to
    lie in front of the head, its front projection unchanged; cap limits the move (head heights),
    pairs gives mirror partners the larger need. Returns the offsets, vertices moved, largest move
    (mm), vertices held at the cap.
    """
    clear = VIEW_CLEAR_MM / H_MM if clear is None else clear
    need = view_need(Vl + D, F, Dh, pose, U, clear, ink, P0)
    if SMOOTH_PUSH and need.any():
        need = ring_max_mean(need, F)
    if pairs is not None:
        need = np.maximum(need, need[pairs])
    capped = 0
    if cap is not None:
        capped = int((need > cap).sum())
        need = np.minimum(need, cap)
    ray = np.asarray(pose["R"], np.float64)[2]
    return D + need[:, None] * ray[None, :], int((need > 0).sum()), float(need.max() * H_MM) if len(need) else 0.0, capped


def ring_max_mean(val, F, k=1):
    """Smooth a per-vertex push over the sheet's mesh without losing any of it: k passes of the 1-ring maximum,
    then k passes of the 1-ring mean; every vertex ends at least at its own value.
    """
    n = len(val)
    E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    E = np.unique(np.sort(np.concatenate([E, E[:, ::-1]]), 1), axis=0)
    a, b = np.concatenate([E[:, 0], E[:, 1], np.arange(n)]), np.concatenate([E[:, 1], E[:, 0], np.arange(n)])
    deg = np.bincount(a, minlength=n).astype(np.float64)
    v = val.astype(np.float64).copy()
    for _ in range(k):
        m = v.copy()
        np.maximum.at(m, a, v[b])
        v = m
    for _ in range(k):
        s = np.zeros(n)
        np.add.at(s, a, v[b])
        v = s / np.maximum(deg, 1.0)
    return np.maximum(v, val)


def push_full_and_half(Vl, D, V1, V05, Fface, F=None):
    """Apply push_out at full weight, then at half weight (the sheet at rest + D / 2 against the skin at half
    weight V05, the push doubled into the offset), then at full weight once more. F: the sheet's triangles
    (SMOOTH_PUSH). Returns the offsets, the vertices pushed and the largest push (mm).
    """
    D, cnt, mx = push_out(Vl, D, V1, Fface, F=F)
    h, c2, m2 = push_out(Vl, 0.5 * D, V05, Fface, F=F)
    D = D + 2.0 * (h - 0.5 * D)
    D, c3, m3 = push_out(Vl, D, V1, Fface, F=F)
    return D, cnt + c2, max(mx, 2 * m2, m3)


def _brow_eye_gap_scales(Vl, o_by_n, eye_sheets, tg, pose_, U_, frac):
    """The scale (<= 1) of the brow's offset, per expression, that keeps frac of the rest gap between the brow's
    ink and the eye's ink in the drawing camera's view. Returns ({expression: scale}, record).
    """
    from vroidfit_tex_util import project_np
    bm = tg["brow"]
    em = tg["eyeline"] | tg["eyelash"]
    Hm, Wm = bm.shape
    cols = np.nonzero(bm.any(0) & em.any(0))[0]
    if len(cols) == 0:
        return {}, {"columns": 0}
    rows = np.arange(Hm)[:, None]
    ybb = np.where(bm[:, cols], rows, -1).max(0).astype(np.float64)
    eye_cols = em[:, cols]
    yet = np.where(eye_cols, rows, Hm + 1).min(0).astype(np.float64)
    ok = yet > ybb
    cols, ybb, yet = cols[ok], ybb[ok], yet[ok]
    gap0 = yet - ybb
    proj = lambda V: (project_np(V.astype(np.float32), pose_)[0].astype(np.float64) + 0.5) * U_
    Pb0 = proj(Vl)
    tb = cKDTree(Pb0)
    Ve = np.concatenate([s["V"] for s in eye_sheets])
    Pe0 = proj(Ve)
    te = cKDTree(Pe0)
    qb = np.stack([cols + 0.5, ybb + 0.5], 1)
    qe = np.stack([cols + 0.5, yet + 0.5], 1)

    def idw(tree, D, q):
        d, j = tree.query(q, k=4)
        w = 1.0 / np.maximum(d, 1e-3)
        return (D[j] * w).sum(1) / w.sum(1)
    scales, rec = {}, {"columns": int(len(cols)), "rest_gap_crop_px_min_median": [round(float(gap0.min()) / U_, 2), round(float(np.median(gap0)) / U_, 2)], "frac": frac}
    for n, o in o_by_n.items():
        dyb = idw(tb, proj(Vl + o)[:, 1] - Pb0[:, 1], qb)
        De = np.concatenate([s["offs"][n] for s in eye_sheets])
        dye = idw(te, proj(Ve + De)[:, 1] - Pe0[:, 1], qe)
        allow = (1.0 - frac) * gap0 + dye
        need = dyb > 1e-6
        s = 1.0
        if need.any():
            s = float(np.clip(np.min(allow[need] / dyb[need]), 0.0, 1.0))
        scales[n] = s
        left = gap0 - (s * dyb - dye)
        rec[n] = {"scale": round(s, 3), "gap_left_crop_px_min": round(float(left.min()) / U_, 2),
                  "unscaled_gap_left_crop_px_min": round(float((gap0 - (dyb - dye)).min()) / U_, 2)}
    return scales, rec


def build_brow7(vro, Vt, Fs, Vf, z, Dt_skin, Df, nrow, smooth=None, stretch=None, eye_sheets=None):
    """Build VRoid's brow sheet on the fitted head: placed at VRoid's own height, with VRoid's own motion
    relative to the skin at the bound point, stretched in its plane to cover the drawn brow (cover_stretch)
    and pushed out of the skin at rest and in every expression. Returns (sheet, record).
    """
    Fl = vro["brow_F"]
    used = np.unique(Fl)
    X = vro["P"][used]
    bd = L6.bind(X, Vt, Fs)
    Vl = L6.place(bd, Vf, Fs, gap=GAP, flat=None)
    Vf_s, Fface, Vexp_s, Vexp05_s, F_all = smooth
    Fb = np.searchsorted(used, Fl)
    d0, cnt0, mx0 = push_out(Vl, np.zeros_like(Vl), Vf_s, Fface, F=Fb)
    Vl = Vl + d0
    pushed = {"rest": [cnt0, round(mx0, 2)]}
    srec = None
    nb_ = len(used)
    Eb = np.concatenate([Fb[:, [0, 1]], Fb[:, [1, 2]], Fb[:, [2, 0]]])
    Eb = np.unique(np.sort(np.concatenate([Eb, Eb[:, ::-1]]), 1), axis=0)
    ea, eb = np.concatenate([Eb[:, 0], Eb[:, 1]]), np.concatenate([Eb[:, 1], Eb[:, 0]])
    degb = np.maximum(np.bincount(ea, minlength=nb_), 1)[:, None].astype(np.float64)

    def smooth_delta(X, it):
        """Laplacian smoothing over the brow's mesh (lambda 0.5)."""
        for _ in range(it):
            s = np.zeros_like(X)
            np.add.at(s, ea, X[eb])
            X = X + 0.5 * (s / degb - X)
        return X
    if stretch is not None and stretch[0].get("brow") is not None:
        tg, pose_, H_, W_, U_ = stretch
        Vl, srec = cover_stretch(Vl, np.searchsorted(used, Fl), tg["brow"], pose_, Vf_s, F_all, H_, W_, U_)
        d1, c1, m1 = push_out(Vl, np.zeros_like(Vl), Vf_s, Fface, F=Fb)
        Vl = Vl + d1
        pushed["rest_after_stretch"] = [c1, round(m1, 2)]
    offs = {}
    o_all = {}
    for n in EXPR:
        o = L6.layer_offsets(bd, Fs, Vt, Vf[:nrow], Dt_skin[n], Df[n][:nrow], vro["offs"][n][used])
        if BROW_DELTA_SMOOTH:
            dv = vro["offs"][n][used].astype(np.float64)
            o = dv + smooth_delta(o - dv, BROW_DELTA_SMOOTH)
        o_all[n] = o
    gap_rec = None
    if BROW_EYE_GAP is not None and stretch is not None and eye_sheets and stretch[0].get("brow") is not None:
        tg_g, pose_g, _, _, U_g = stretch
        sc_, gap_rec = _brow_eye_gap_scales(Vl, o_all, eye_sheets, tg_g, pose_g, U_g, BROW_EYE_GAP)
        for n in sc_:
            o_all[n] = o_all[n] * sc_[n]
    for n in EXPR:
        o = o_all[n]
        offs[n], cnt, mx = push_full_and_half(Vl, o, Vexp_s[n], Vexp05_s[n], Fface, F=Fb)
        pushed[n] = [cnt, round(mx, 2)]
    h = bd["coef"][:, 2] * H_MM
    rec = {"vertices": int(len(used)), "triangles": int(len(Fl)),
           "height_above_vroid_skin_mm": {"min": round(float(h.min()), 3), "median": round(float(np.median(h)), 3), "max": round(float(h.max()), 3)},
           "rest": "VRoid's own heights (at least 0.3 mm), pushed out of our skin",
           "expressions": "the skin at the bound point + VRoid's own brow motion, pushed out of our skin in every expression",
           "pushed_above_skin_vertices_max_mm": pushed, "cover_stretch": srec, "brow_eye_gap": gap_rec}
    return {"V": Vl, "F": np.searchsorted(used, Fl), "UV": vro["brow_UV"][used], "offs": offs, "bind": bd, "vroid_idx": used}, rec


def build7(stem, asm_dir, vro, with_brow=True, stretch=None):
    """Build the eyeline and eyelash sheets of one head at VRoid's own heights, kept in front of the
    skin, with their expression offsets (VRoid's sheet motion riding the head's rims, or bound to
    the lid skin with SKIN_BIND); with_brow adds the brow sheet. Returns (sheets, record, asm.npz,
    VRoid's skin faces in template rows).
    """
    v2r, Vt = L6.template_rows_of_vroid(vro["P"])
    sF = vro["skin_F"]
    keep = (v2r[sF] >= 0).all(1)
    Fs = v2r[sF[keep]]
    z = np.load(Path(asm_dir) / stem / "asm.npz", allow_pickle=True)
    Vf = z["V"].astype(np.float64)
    mo = np.load(Path(asm_dir) / stem / "morphs.npz")
    nrow = len(Vt)
    ok = v2r >= 0
    Dt_rim = {}
    for n in EXPR:
        a = np.zeros((nrow, 3))
        a[v2r[ok]] = vro["offs"][n][ok]
        Dt_rim[n] = a
    Df = {n: mo[n].astype(np.float64)[:len(Vf)] for n in EXPR}
    from vroidfit_render import subdivide_skin
    Vf_s, F_s, P_s, _ = subdivide_skin(Vf, z["F"], z["part"])
    face_code = np.unique(z["part"][z["part_name"].astype(str) == "face"])
    Fface_s = F_s[np.isin(P_s, face_code)]
    Vexp_s = {n: subdivide_skin(Vf + Df[n], z["F"], z["part"])[0] for n in EXPR}
    Vexp05_s = {n: subdivide_skin(Vf + 0.5 * Df[n], z["F"], z["part"])[0] for n in EXPR}
    out, rec = {}, {}
    for nm in ("eyeline", "eyelash"):
        Fl = vro[nm + "_F"]
        used = np.unique(Fl)
        X = vro["P"][used]
        bd = L6.bind(X, Vt, Fs)
        Vl = L6.place(bd, Vf, Fs, gap=GAP, flat=None)
        offs, over_skin = rim_offsets7(X, {n: vro["offs"][n][used] for n in EXPR}, Vt, Dt_rim, Vf, Df,
                                       nm == "eyelash", bd, Fs, EXPR)
        pushed = {}
        Fface = Fface_s
        d0, cnt0, mx0 = push_out(Vl, np.zeros_like(Vl), Vf_s, Fface, F=np.searchsorted(used, Fl))
        Vl = Vl + d0
        pushed["rest"] = [cnt0, round(mx0, 2)]
        srec = None
        vrec = None
        Floc = np.searchsorted(used, Fl)
        if stretch is not None:
            tg, pose_, H_, W_, U_ = stretch
            Vl_pre = Vl.copy()
            Vl, srec = cover_stretch(Vl, Floc, tg[nm], pose_, Vf_s, F_s, H_, W_, U_, iters=COVER_ITERS)
            d1, c1, m1 = push_out(Vl, np.zeros_like(Vl), Vf_s, Fface, F=Floc)
            Vl = Vl + d1
            sj_p = Path(asm_dir) / stem / "sym.json"
            if nm in SYM_SHEETS and sj_p.exists():
                Vl, symrec = sym_sheet(Vl, Vl_pre, X, json.loads(sj_p.read_text())["mirror_map"])
                d1b, c1b, m1b = push_out(Vl, np.zeros_like(Vl), Vf_s, Fface, F=Floc)
                Vl = Vl + d1b
                symrec["pushed_after_mm"] = [c1b, round(m1b, 3)]
                if SYM_COVER_ROUNDS > 1:
                    more = []
                    for _r in range(SYM_COVER_ROUNDS - 1):
                        Vl, s2 = cover_stretch(Vl, Floc, tg[nm], pose_, Vf_s, F_s, H_, W_, U_, iters=COVER_ITERS)
                        Vl = Vl + push_out(Vl, np.zeros_like(Vl), Vf_s, Fface, F=Floc)[0]
                        Vl, s3 = sym_sheet(Vl, Vl_pre, X, json.loads(sj_p.read_text())["mirror_map"])
                        Vl = Vl + push_out(Vl, np.zeros_like(Vl), Vf_s, Fface, F=Floc)[0]
                        more.append({"stretch": s2["iterations"], "mirror_moved_mm_p50_p95_max": s3["vertices_moved_mm_p50_p95_max"]})
                    symrec["more_rounds"] = more
                foot_, _, _ = _footprint_U(Vl, Floc, pose_, H_, W_, U_)
                symrec["uncovered_after_px_at_crop"] = round(float((tg[nm] & ~foot_).sum()) / U_ / U_, 1)
                del foot_
                srec = dict(srec or {}, symmetrized=symrec)
            stroke = None
            if nm == "eyelash" and LASH_STROKE and "lash_tip_lab" in tg:
                Dh_s = head_depth(Vf_s, faces_near(Vf_s, F_s, Vl, pose_), pose_, H_, W_, U_)
                st_a, st_rgb, st_proj, st_rec = lash_strokes_uv(Vl, Floc, vro[nm + "_UV"][used], pose_, tg["lash_tip_lab"],
                                                                tg["lash_info"], tg["ink_a"], tg["open_U"], H_, W_, U_,
                                                                band_U=tg.get("band_U"), Dh=Dh_s, ink_c=tg.get("ink_c"))
                del Dh_s
                tg[nm + "_push_ink"] = ndimage.binary_dilation(st_proj, iterations=int(round(VIEW_INK_GROW_PX * U_)))
                stroke = (st_a, st_rgb, st_rec)
                del st_proj
            if nm in VIEW_PUSH or (INK7 and nm == "eyelash"):
                from vroidfit_tex_util import project_np
                ink_m = tg.get(nm + "_push_ink")
                P0 = (project_np(Vl.astype(np.float32), pose_)[0].astype(np.float64) + 0.5) * U_
                cap = VIEW_PUSH_MAX_MM / H_MM
                cap_rest = (VIEW_PUSH_REST_MM if VIEW_PUSH_REST_MM is not None else VIEW_PUSH_MAX_MM) / H_MM
                sel = faces_near(Vf_s, F_s, Vl, pose_)
                Dh0 = head_depth(Vf_s, sel, pose_, H_, W_, U_)
                pairs_ = None
                if ((SYM_VIEW_PUSH and nm in SYM_SHEETS) or nm in SYM_PUSH_SHEETS) and (Path(asm_dir) / stem / "sym.json").exists():
                    pairs_ = cKDTree(X).query(X * D_MIRROR)[1]
                d2, c2, m2, k2 = view_push(Vl, np.zeros_like(Vl), Floc, Dh0, pose_, U_, ink=ink_m, P0=P0, cap=cap_rest, pairs=pairs_)
                Vl = Vl + d2
                vrec = {"rest": [c2, round(m2, 3), k2]}
                if VIEW_PUSH_REST_MM is not None or pairs_ is not None:
                    vrec["rest_cap_mm_and_mirror_pairs"] = [round(cap_rest * H_MM, 3), pairs_ is not None]
                del Dh0
        lrec = None
        if nm == "eyelash" and LASH_ROOT_FOLLOW and "eyeline" in out:
            E = out["eyeline"]
            t_, b_, dist_ = closest_tri_bary(Vl, E["V"], E["F"])
            d0, d1 = LASH_ROOT_FOLLOW
            u_ = np.clip((dist_ * H_MM - d0) / (d1 - d0), 0.0, 1.0)
            w_ = 1.0 - u_ * u_ * (3.0 - 2.0 * u_)
            Eo = (E["offs_pre_rebuild"] if "offs_pre_rebuild" in E else
                  E["offs_pre_cover"] if (LASH_FOLLOW_COVER and "offs_pre_cover" in E) else E["offs"])
            for n in EXPR:
                Dl = (b_[:, :, None] * Eo[n][E["F"][t_]]).sum(1)
                offs[n] = w_[:, None] * Dl + (1.0 - w_[:, None]) * offs[n]
            lrec = {"within_mm": [d0, d1], "vertices_following_fully": int((w_ > 0.999).sum()),
                    "vertices_partly": int(((w_ > 0.001) & (w_ <= 0.999)).sum()), "vertices": int(len(w_))}
        brec = None
        if SKIN_BIND:
            roots = (rim_roots(X, Vt, Vf, upper_only=True) if nm == "eyelash" else
                     rim_roots(X, Vt, Vf, upper_only=False) if SKIN_BIND == "rim" else None)
            offs, bdist = skin_bind_offsets(Vl, Vf_s, Fface_s, {n: Vexp_s[n] for n in EXPR}, roots=roots)
            brec = {"bound_by": ("its root on our rim (arc fraction as on VRoid's rim; the upper arc for the lashes, the nearer "
                                 "arc for the eyeline)") if roots is not None else "each vertex",
                    "binding_distance_mm_p50_p90_max": [round(float(np.percentile(bdist, p)) * H_MM, 2) for p in (50, 90)] +
                                                        [round(float(bdist.max()) * H_MM, 2)]}
        cfrec = None
        if nm == "eyeline" and CREASE_FOLLOW_PX is not None and stretch is not None and tg.get("crease_m") is not None:
            from vroidfit_tex_util import project_np
            Pp_ = (project_np(Vl.astype(np.float32), pose_)[0].astype(np.float64) + 0.5) * U_
            Hm_, Wm_ = tg["crease_m"].shape
            xi_ = np.clip(np.round(Pp_[:, 0]).astype(int), 0, Wm_ - 1)
            yi_ = np.clip(np.round(Pp_[:, 1]).astype(int), 0, Hm_ - 1)
            cm_ = tg["crease_m"]
            band_ = tg["eyeline"] & ~ndimage.binary_dilation(cm_, iterations=U_)
            bz_ = ndimage.binary_dilation(band_, iterations=U_)
            cz_ = ndimage.binary_dilation(cm_, iterations=int(round(CREASE_FOLLOW_PX * U_)))
            is_c = cz_[yi_, xi_] & ~bz_[yi_, xi_]
            is_b = bz_[yi_, xi_]
            cfrec = {"within_crop_px": CREASE_FOLLOW_PX, "crease_vertices": int(is_c.sum()), "band_vertices": int(is_b.sum())}
            if is_c.any() and is_b.sum() >= 4:
                bidx_ = np.nonzero(is_b)[0]
                dd_, jj_ = cKDTree(Pp_[is_b]).query(Pp_[is_c], k=4)
                ww_ = 1.0 / np.maximum(dd_, 1e-3)
                ww_ /= ww_.sum(1, keepdims=True)
                moved_ = []
                for n in EXPR:
                    new_ = (offs[n][bidx_[jj_]] * ww_[:, :, None]).sum(1)
                    moved_.append(float(np.linalg.norm(new_ - offs[n][is_c], axis=1).max()) * H_MM)
                    offs[n] = offs[n].copy()
                    offs[n][is_c] = new_
                cfrec["offset_change_mm_max"] = round(max(moved_), 2)
        bcrec = None

        def pushes(n):
            offs[n], cnt, mx = push_full_and_half(Vl, offs[n], Vexp_s[n], Vexp05_s[n], Fface, F=Floc)
            pushed[n] = [cnt, round(mx, 2)]
            if vrec is not None:
                Dn = head_depth(Vexp_s[n], sel, pose_, H_, W_, U_)
                D05 = head_depth(Vexp05_s[n], sel, pose_, H_, W_, U_)
                kw = dict(ink=ink_m, P0=P0, cap=cap)
                o, c_a, m_a, k_a = view_push(Vl, offs[n], Floc, Dn, pose_, U_, **kw)
                h, c_b, m_b, k_b = view_push(Vl, 0.5 * o, Floc, D05, pose_, U_, **kw)
                o = o + 2.0 * (h - 0.5 * o)
                o, c_c, m_c, k_c = view_push(Vl, o, Floc, Dn, pose_, U_, **kw)
                offs[n] = o
                vrec[n] = [c_a + c_b + c_c, round(max(m_a, 2 * m_b, m_c), 3), k_a + k_b + k_c]
                del Dn, D05
        for n in EXPR:
            pushes(n)
        rcrec = None
        if nm == "eyeline" and REBUILD_CLOSE and stretch is not None:
            import vroidfit_closeline as vcl
            import vroidfit_bandcover as vbc
            kind_, eye_ = vbc.strips(Vl, Floc, pose_, tg["mid_x"])
            rims = {}
            for sd in (-1, 1):
                up_, _lo = L6.rim_arcs(Vt, sd)
                xy_r, _ = vcl._proj(Vf[up_], pose_)
                e_ = "L" if xy_r[:, 0].mean() < tg["mid_x"] else "R"
                if abs(xy_r[0, 0] - tg["mid_x"]) > abs(xy_r[-1, 0] - tg["mid_x"]):
                    up_ = up_[::-1]
                rims[e_] = {"rest": Vf[up_].astype(np.float64)}
                for n in vbc.CLOSED:
                    if n in Df:
                        rims[e_][n] = (Vf[up_] + Df[n][up_]).astype(np.float64)
            targets_ = {}
            for n, eyes_ in vbc.CLOSED.items():
                if n not in offs:
                    continue
                if eyes_ is None:
                    mv_ = {e_: float(np.abs(rims[e_][n] - rims[e_]["rest"]).max()) for e_ in rims}
                    eyes_ = (max(mv_, key=mv_.get),)
                targets_[n] = eyes_
            Drest_ = head_depth(Vf_s, sel, pose_, H_, W_, U_)
            Dcl_ = {n: head_depth(Vexp_s[n], sel, pose_, H_, W_, U_) for n in targets_}
            offs_pre_rebuild = {n: o.copy() for n, o in offs.items()}
            rcrec = vcl.rebuild_close(Vl, offs, kind_ == "upper", eye_, pose_, U_, rims, Drest_, Dcl_, targets_)
            del Drest_, Dcl_
            for n in targets_:
                pushes(n)
        urec = None
        inked_f = None
        if nm == "eyeline" and UNFOLD_SHEET and stretch is not None:
            import vroidfit_bandcover as vbc
            tri_, _ = vbc._trace(Vl, Floc, pose_, tg["eyeline"], H_, W_, U_, _depth_U)
            inked_f = np.zeros(len(Floc), bool)
            inked_f[np.unique(tri_)] = True
            vin_ = np.zeros(len(Vl), bool)
            vin_[np.unique(Floc[inked_f])] = True
            inked_f = inked_f | vin_[Floc].any(1)
            urec = {}

            def unfold(n, tag_):
                hist = []
                if UNFOLD_SHEET == "xy":
                    d_, r_ = vbc.unfold_offsets(Vl, Floc, offs[n], inked_f, grow=False, sweeps=100, xy_only=True)
                    hist.append(r_)
                    offs[n] = d_
                for k_ in range(3 if UNFOLD_SHEET != "xy" else 0):
                    d_, r_ = vbc.unfold_offsets(Vl, Floc, offs[n], inked_f, grow=False, sweeps=100)
                    hist.append(r_)
                    if not r_["rounds"]:
                        break
                    offs[n] = d_
                    pushes(n)
                fl_, first_ = vbc.turned_over(Vl, Floc, offs[n], inked_f)
                urec.setdefault(n, {})[tag_] = {"passes": hist, "turned_faces_at_the_end": int(fl_.sum()),
                                               "from_weight": float(np.nanmin(first_)) if fl_.any() else None}
            for n in EXPR:
                unfold(n, "expression")
        frec = None
        if nm == "eyelash" and "offs_pre_rebuild" in out.get("eyeline", {}):
            E = out["eyeline"]
            t2_, b2_, _ = closest_tri_bary(Vl, E["V"], E["F"])
            frec = {}
            for n in E["offs_pre_rebuild"]:
                dE = E["offs"][n] - E["offs_pre_rebuild"][n]
                if np.abs(dE).max() * H_MM < 1e-6:
                    continue
                offs[n] = offs[n] + (b2_[:, :, None] * dE[E["F"][t2_]]).sum(1)
                frec[n] = round(float(np.abs(dE).max() * H_MM), 2)
                pushes(n)
        elif nm == "eyelash" and LASH_FOLLOW_COVER and out.get("eyeline", {}).get("cover_rec"):
            import vroidfit_bandcover as vbc
            frec = vbc.add_cover_field(Vl, offs, pose_, tg["mid_x"], out["eyeline"]["cover_rec"])
            for n in vbc.CLOSED:
                if n in offs:
                    pushes(n)
        if nm == "eyeline" and BAND_COVER and stretch is not None and "band_cls" in tg:
            import vroidfit_bandcover as vbc
            offs_pre_cover = {n: o.copy() for n, o in offs.items()}
            if TUCK_LOWER:
                bcrec = vbc.tuck_lower_smooth(Vl, Floc, offs, pose_, H_, W_, U_,
                                              tg["band_cls"] | tg["low_cls"] | tg.get("eyeline_inner", False), tg["mid_x"], _depth_U)
            elif BAND_COVER_SMOOTH:
                bcrec = vbc.band_cover_offsets_smooth(Vl, Floc, offs, pose_, H_, W_, U_,
                                                      tg["band_cls"] | tg["low_cls"] | tg.get("eyeline_inner", False),
                                                      tg["mid_x"], _depth_U)
            else:
                bcrec = vbc.band_cover_offsets(Vl, Floc, offs, pose_, H_, W_, U_, tg["band_cls"] | tg["low_cls"], tg["mid_x"],
                                               _depth_U)
            for n in vbc.CLOSED:
                if n in offs:
                    offs[n], _, _ = push_full_and_half(Vl, offs[n], Vexp_s[n], Vexp05_s[n], Fface, F=Floc)
                    if urec is not None and TUCK_LOWER:
                        unfold(n, "after_the_tuck")
                    elif urec is not None:
                        fl_, first_ = vbc.turned_over(Vl, Floc, offs[n], inked_f)
                        urec.setdefault(n, {})["after_the_cover"] = {"turned_faces": int(fl_.sum()),
                                                                      "from_weight": float(np.nanmin(first_)) if fl_.any() else None}
            if TUCK_LOWER:
                bcrec["second_pass"] = vbc.tuck_lower_smooth(Vl, Floc, offs, pose_, H_, W_, U_,
                                                             tg["band_cls"] | tg["low_cls"] | tg.get("eyeline_inner", False),
                                                             tg["mid_x"], _depth_U).get("targets")
                if urec is not None:
                    for n in vbc.CLOSED:
                        if n in offs:
                            unfold(n, "after_the_second_tuck")
        trec = None
        offs_pre_tail = None
        tail_rims_ = None
        fan_rec = None
        if nm == "eyeline" and SHRINK_TAIL is not None and stretch is not None:
            import vroidfit_closeline as vcl
            import vroidfit_bandcover as vbc
            kind_, eye_ = vbc.strips(Vl, Floc, pose_, tg["mid_x"])
            rims, targets_ = {}, {}
            for sd in (-1, 1):
                up_, lo_ = L6.rim_arcs(Vt, sd)
                xy_r, _ = vcl._proj(Vf[up_], pose_)
                e_ = "L" if xy_r[:, 0].mean() < tg["mid_x"] else "R"
                if abs(xy_r[0, 0] - tg["mid_x"]) > abs(xy_r[-1, 0] - tg["mid_x"]):
                    up_ = up_[::-1]
                rims[e_] = {"rest": Vf[up_].astype(np.float64)}
                if TAIL_LOWER:
                    xy_l, _ = vcl._proj(Vf[lo_], pose_)
                    if abs(xy_l[0, 0] - tg["mid_x"]) > abs(xy_l[-1, 0] - tg["mid_x"]):
                        lo_ = lo_[::-1]
                    rims[e_]["low"] = Vf[lo_].astype(np.float64)
                for n in vbc.CLOSED:
                    if n in Df:
                        rims[e_][n] = (Vf[up_] + Df[n][up_]).astype(np.float64)
            for n, eyes_ in vbc.CLOSED.items():
                if n not in offs:
                    continue
                if eyes_ is None:
                    mv_ = {e_: float(np.abs(rims[e_][n] - rims[e_]["rest"]).max()) for e_ in rims}
                    eyes_ = (max(mv_, key=mv_.get),)
                targets_[n] = eyes_
            offs_pre_tail = {n: o.copy() for n, o in offs.items()}
            tail_rims_ = rims
            trec = vcl.shrink_tail(Vl, Floc, offs, kind_ == "upper", eye_, pose_, rims, targets_, k=float(SHRINK_TAIL),
                                   s0=vcl.TAIL_S0 if TAIL_S0 is None else float(TAIL_S0),
                                   sel_lower=(kind_ == "lower") if TAIL_LOWER else None, rot_at=TAIL_ROT_AT)
            for n in targets_:
                offs[n], c_, m_ = push_full_and_half(Vl, offs[n], Vexp_s[n], Vexp05_s[n], Fface, F=Floc)
                trec.setdefault(n, {})["pushed_after_vertices_max_mm"] = [c_, round(m_, 2)]
        if nm == "eyelash" and "offs_pre_tail" in out.get("eyeline", {}):
            import vroidfit_bandcover as vbc
            E = out["eyeline"]
            kE_, _eE = vbc.strips(E["V"], E["F"], pose_, tg["mid_x"])
            FE_up = E["F"][(kE_[E["F"]] == "upper").all(1)]
            t3_, b3_, _ = closest_tri_bary(Vl, E["V"], FE_up)
            trec = {}
            changed_ = []
            for n in E["offs_pre_tail"]:
                dE = E["offs"][n] - E["offs_pre_tail"][n]
                if np.abs(dE).max() * H_MM < 1e-6:
                    continue
                offs[n] = offs[n] + (b3_[:, :, None] * dE[FE_up[t3_]]).sum(1)
                trec[n] = round(float(np.abs(dE).max() * H_MM), 2)
                changed_.append(n)
                if not LASH_RIGID:
                    pushes(n)
            if LASH_RIGID and stroke is not None and changed_:
                import vroidfit_rigidlash as vrl
                vg_, groups_, raster_, grec_ = vrl.lash_groups(Vl, Floc, vro[nm + "_UV"][used], stroke[0], TEX)
                roots_ = vrl.lash_roots(Vl, Floc, groups_, raster_, pose_, tg["band_cls"], U_)
                del raster_
                rrec_ = vrl.rigid_offsets(Vl, offs, vg_, roots_, E["V"], FE_up, E["offs"], changed_, LASH_RIGID, closest_tri_bary)
                gids_ = [g for g in np.unique(vg_) if g >= 0]

                def gmax(P):
                    P = P.copy()
                    for g in gids_:
                        ii = np.nonzero(vg_ == g)[0]
                        if P.ndim == 2:
                            P[ii] = P[ii[np.argmax(np.linalg.norm(P[ii], axis=1))]]
                        else:
                            P[ii] = P[ii].max()
                    return P
                ray_ = np.asarray(pose_["R"], np.float64)[2]
                prec_ = {}
                for n in changed_:
                    D_ = offs[n]
                    p1, _, _ = push_out(Vl, D_, Vexp_s[n], Fface)
                    D_ = D_ + gmax(p1 - D_)
                    h1, _, _ = push_out(Vl, 0.5 * D_, Vexp05_s[n], Fface)
                    D_ = D_ + 2.0 * gmax(h1 - 0.5 * D_)
                    p2, _, _ = push_out(Vl, D_, Vexp_s[n], Fface)
                    D_ = D_ + gmax(p2 - D_)
                    sk_ = float(np.linalg.norm(D_ - offs[n], axis=1).max() * H_MM)
                    vw_ = 0.0
                    if vrec is not None:
                        Dn_ = head_depth(Vexp_s[n], sel, pose_, H_, W_, U_)
                        D05_ = head_depth(Vexp05_s[n], sel, pose_, H_, W_, U_)

                        def vneed(Dc, Dh):
                            nd = np.minimum(view_need(Vl + Dc, Floc, Dh, pose_, U_, VIEW_CLEAR_MM / H_MM, ink_m, P0), cap)
                            return gmax(nd)
                        q0 = D_.copy()
                        D_ = D_ + vneed(D_, Dn_)[:, None] * ray_[None, :]
                        D_ = D_ + 2.0 * vneed(0.5 * D_, D05_)[:, None] * ray_[None, :]
                        D_ = D_ + vneed(D_, Dn_)[:, None] * ray_[None, :]
                        vw_ = float(np.linalg.norm(D_ - q0, axis=1).max() * H_MM)
                        del Dn_, D05_
                    offs[n] = D_
                    prec_[n] = {"skin_push_mm_max": round(sk_, 3), "view_push_mm_max": round(vw_, 3)}
                trec = {"band_change_mm_max": trec, "lashes": grec_,
                        "roots": {str(g): {"edge_distance_crop_px": r[1], "texels": r[2]} for g, r in roots_.items()},
                        "rigid": rrec_, "pushed_per_lash": prec_, "mode": LASH_RIGID}
        if nm == "eyelash" and LASH_FAN and stretch is not None and stroke is not None and "eyeline" in out:
            import vroidfit_rigidlash as vrl
            import vroidfit_bandcover as vbc
            import vroidfit_closeline as vcl
            E = out["eyeline"]
            kE_, eE_ = vbc.strips(E["V"], E["F"], pose_, tg["mid_x"])
            FE_up = E["F"][(kE_[E["F"]] == "upper").all(1)]
            vg_, groups_, raster_, grec_ = vrl.lash_groups(Vl, Floc, vro[nm + "_UV"][used], stroke[0], TEX)
            proots_ = vrl.piece_roots(Vl, Floc, groups_, raster_, pose_, tg["band_cls"], U_)
            del raster_
            if LASH_FAN == "band":
                keys_ = [n for n in ("blink", "joy", "blink_l", "blink_r") if n in offs and n in E.get("offs_pre_tail", {})]
            else:
                keys_ = [n for n in ("blink", "blink_l", "blink_r") if n in offs]
            xyv_, _ = vcl._proj(Vl, pose_)
            fan_rec = {"mode": LASH_FAN, "keys": keys_, "lashes": grec_, "groups": {}, "pushed_per_group": {}}
            if LASH_FAN_ATTACH:
                prE_, _zE = vcl._proj(E["V"], pose_)
                FbE_ = {e: FE_up[(eE_[FE_up] == e).all(1)] for e in ("L", "R")}
                gin_ = ndimage.gaussian_filter(ndimage.distance_transform_edt(tg["band_cls"]).astype(np.float32), 2.0)
                gy_, gx_ = np.gradient(gin_)
                gn_ = np.maximum(np.hypot(gx_, gy_), 1e-6)
                gdir_ = np.stack([gx_ / gn_, gy_ / gn_], 0)
                del gy_, gx_, gn_
            for g, ls in groups_.items():
                idx = np.nonzero(vg_ == g)[0]
                e_ = "L" if xyv_[idx, 0].mean() < tg["mid_x"] else "R"
                Rr = np.stack([proots_[l][0] for l in ls])
                dd = np.linalg.norm(Vl[idx][None, :, :] - Rr[:, None, :], axis=2)
                rootv = np.unique(np.argsort(dd, axis=1)[:, :2].ravel())
                w_ = np.ones(len(idx))
                w_[rootv] = LASH_FAN_ROOT_W
                use_band = LASH_FAN == "band" and len(ls) > 1 and E.get("tail_rims") is not None and e_ in E["tail_rims"]
                gr = {"pieces": [int(l) for l in ls], "eye": e_, "vertices": int(len(idx)), "root_vertices": int(len(rootv)),
                      "how": "band" if use_band else "target"}
                if use_band:
                    P0_, S0_, N0_, _c = vcl.rim_param(E["tail_rims"][e_]["rest"], pose_)
                    Fb_ = FE_up[(eE_[FE_up] == e_).all(1)]
                    rxy_, _ = vcl._proj(Rr, pose_)
                    sr_, _t = vcl._nearest_param(rxy_, P0_, S0_, N0_)
                    if LASH_FAN_BAND_S is not None:
                        s_list = list(np.linspace(LASH_FAN_BAND_S[0], LASH_FAN_BAND_S[1], 4))
                    else:
                        s_lo = min(float(sr_.min()), 0.85)
                        s_list = list(np.linspace(s_lo, vcl.TAIL_S0, 4)) + [1.0]
                    gr["root_s"] = [round(float(v), 3) for v in sr_]
                    gr["band_s_sampled"] = [round(float(v), 3) for v in s_list]
                for n in keys_:
                    X = Vl[idx]
                    if use_band:
                        Pb, Qb = vcl.band_points(E["V"], Fb_, E["offs"][n], pose_, P0_, S0_, N0_, s_list, (-2.0, 0.0, 2.0))
                        R_, t_ = vrl.kabsch(Pb, Qb)
                    elif LASH_FAN_INNER == "similar" and len(ls) == 1:
                        sc_, R_, t_ = vrl.umeyama(X, X + offs[n][idx], w_)
                        R_ = sc_ * R_
                    else:
                        R_, t_ = vrl.kabsch(X, X + offs[n][idx], w_)
                    Y = X @ R_.T + t_
                    Rn_ = R_ / max(np.cbrt(abs(np.linalg.det(R_))), 1e-12)
                    att = None
                    if LASH_FAN_ATTACH:
                        tgt_, cur_, half_ = [], [], []
                        for l in ls:
                            r3 = proots_[l][0]
                            q0, _z0 = vcl._proj(r3[None, :], pose_)
                            q0 = q0[0]
                            qi = np.clip(np.round((q0 + 0.5) * U_ - 0.5).astype(int), 0, np.array(gin_.shape[::-1]) - 1)
                            q1 = q0 + 1.5 * gdir_[:, qi[1], qi[0]]
                            jb, bb_, _n = vcl._locate2d(q1, prE_, FbE_[e_])
                            tri_ = FbE_[e_][jb]
                            Bc = (bb_[:, None] * (E["V"] + E["offs"][n])[tri_]).sum(0)
                            Bh = (bb_[:, None] * (E["V"] + 0.5 * E["offs"][n])[tri_]).sum(0)
                            tgt_.append(vcl._proj(Bc[None, :], pose_)[0][0])
                            half_.append(vcl._proj(Bh[None, :], pose_)[0][0])
                            cur_.append(vcl._proj((r3 @ R_.T + t_)[None, :], pose_)[0][0])
                        th_, c_, sh_ = vrl.procrustes2d(np.array(cur_), np.array(tgt_))
                        Y = vrl.apply2d(Y, pose_, th_, c_, sh_)
                        rY = vrl.apply2d(np.stack([proots_[l][0] @ R_.T + t_ for l in ls]), pose_, th_, c_, sh_)
                        rx_, _ = vcl._proj(rY, pose_)
                        Dr_ = rY - np.stack([proots_[l][0] for l in ls])
                        rh_, _ = vcl._proj(np.stack([proots_[l][0] for l in ls]) + 0.5 * Dr_, pose_)
                        att = {"turn_deg": round(float(np.degrees(th_)), 2), "shift_crop_px": [round(float(v), 2) for v in sh_],
                               "roots_off_their_band_point_crop_px_full": [round(float(v), 2) for v in np.linalg.norm(rx_ - np.array(tgt_), axis=1)],
                               "roots_off_their_band_point_crop_px_half": [round(float(v), 2) for v in np.linalg.norm(rh_ - np.array(half_), axis=1)]}
                    shf = None
                    if LASH_FAN_SHIFT is not None and len(ls) > 1:
                        sgn = 1.0 if float(X[:, 0].mean()) < 0 else -1.0
                        shf = [round(sgn * LASH_FAN_SHIFT[0], 2), round(LASH_FAN_SHIFT[1], 2)]
                        Y = Y + np.array([sgn * LASH_FAN_SHIFT[0], LASH_FAN_SHIFT[1], 0.0]) / H_MM
                    dv = np.linalg.norm(Y - (X + offs[n][idx]), axis=1) * H_MM
                    offs[n][idx] = Y - X
                    gr[n] = {"shift_model_xy_mm": shf,
                             "turn_deg": round(float(np.degrees(np.arccos(np.clip((np.trace(Rn_) - 1.0) / 2.0, -1.0, 1.0)))), 1),
                             "scale": round(float(np.cbrt(abs(np.linalg.det(R_)))), 3),
                             "root_vertices_moved_mm_max": round(float(dv[rootv].max()), 2),
                             "moved_from_before_mm_max": round(float(dv.max()), 2), "roots_attached": att}
                fan_rec["groups"][str(g)] = gr
            gids_ = [g for g in np.unique(vg_) if g >= 0]

            def gmax_(P):
                P = P.copy()
                for g in gids_:
                    ii = np.nonzero(vg_ == g)[0]
                    if P.ndim == 2:
                        P[ii] = P[ii[np.argmax(np.linalg.norm(P[ii], axis=1))]]
                    else:
                        P[ii] = P[ii].max()
                return P
            ray_ = np.asarray(pose_["R"], np.float64)[2]

            def ray_push_(Dc, V1):
                pp, _, _ = push_out(Vl, Dc, V1, Fface)
                dp = pp - Dc
                m_ = np.linalg.norm(dp, axis=1)
                cosr = np.abs(dp @ ray_) / np.maximum(m_, 1e-12)
                need = np.where(m_ > 0, m_ / np.maximum(cosr, 0.25), 0.0)
                return gmax_(need)[:, None] * ray_[None, :]
            for n in keys_:
                D_ = offs[n]
                if LASH_FAN_ATTACH or LASH_FAN_SHIFT is not None:
                    D_ = D_ + ray_push_(D_, Vexp_s[n])
                    D_ = D_ + 2.0 * ray_push_(0.5 * D_, Vexp05_s[n])
                    D_ = D_ + ray_push_(D_, Vexp_s[n])
                else:
                    p1, _, _ = push_out(Vl, D_, Vexp_s[n], Fface)
                    D_ = D_ + gmax_(p1 - D_)
                    h1, _, _ = push_out(Vl, 0.5 * D_, Vexp05_s[n], Fface)
                    D_ = D_ + 2.0 * gmax_(h1 - 0.5 * D_)
                    p2, _, _ = push_out(Vl, D_, Vexp_s[n], Fface)
                    D_ = D_ + gmax_(p2 - D_)
                if LASH_FAN_CLEAR_ALL:
                    gap_ = LASH_FAN_CLEAR_MM / H_MM
                    h2, _, _ = push_out(Vl, 0.5 * D_, Vexp05_s[n], F_s, gap=gap_)
                    D_ = D_ + 2.0 * gmax_(h2 - 0.5 * D_)
                    p3, _, _ = push_out(Vl, D_, Vexp_s[n], F_s, gap=gap_)
                    D_ = D_ + gmax_(p3 - D_)
                sk_ = float(np.linalg.norm(D_ - offs[n], axis=1).max() * H_MM)
                vw_ = 0.0
                if vrec is not None:
                    Dn_ = head_depth(Vexp_s[n], sel, pose_, H_, W_, U_)
                    D05_ = head_depth(Vexp05_s[n], sel, pose_, H_, W_, U_)

                    def vneed_(Dc, Dh):
                        return gmax_(np.minimum(view_need(Vl + Dc, Floc, Dh, pose_, U_, VIEW_CLEAR_MM / H_MM, ink_m, P0), cap))
                    q0 = D_.copy()
                    D_ = D_ + vneed_(D_, Dn_)[:, None] * ray_[None, :]
                    D_ = D_ + 2.0 * vneed_(0.5 * D_, D05_)[:, None] * ray_[None, :]
                    D_ = D_ + vneed_(D_, Dn_)[:, None] * ray_[None, :]
                    vw_ = float(np.linalg.norm(D_ - q0, axis=1).max() * H_MM)
                    del Dn_, D05_
                offs[n] = D_
                fan_rec["pushed_per_group"][n] = {"skin_push_mm_max": round(sk_, 3), "view_push_mm_max": round(vw_, 3)}
        out[nm] = {"V": Vl, "F": np.searchsorted(used, Fl), "UV": vro[nm + "_UV"][used], "offs": offs, "bind": bd, "vroid_idx": used}
        if offs_pre_tail is not None:
            out[nm]["offs_pre_tail"] = offs_pre_tail
            out[nm]["tail_rims"] = tail_rims_
        if bcrec is not None and BAND_COVER_SMOOTH:
            out[nm]["offs_pre_cover"], out[nm]["cover_rec"] = offs_pre_cover, bcrec
        if nm == "eyeline" and rcrec is not None:
            out[nm]["offs_pre_rebuild"] = offs_pre_rebuild
        if stretch is not None and stroke is not None:
            out[nm]["stroke"] = stroke
        if bcrec is not None:
            import vroidfit_bandcover as vbc
            out[nm]["F"], bcrec["lower_strip_triangles_first"] = vbc.lower_first(out[nm]["F"], Vl, pose_, tg["mid_x"])
        h = bd["coef"][:, 2] * H_MM
        rec[nm] = {"vertices": int(len(used)), "triangles": int(len(Fl)),
                   "height_above_vroid_skin_mm": {"min": round(float(h.min()), 3), "median": round(float(np.median(h)), 3), "max": round(float(h.max()), 3)},
                   "rest": "VRoid's own heights (at least 0.3 mm)",
                   "expressions": ("bound to our lid skin (skin_bind_offsets): the point on the smoothed face skin and the offset "
                                   "turned by that triangle's rotation" if brec is not None else
                                   "VRoid's own sheet motion riding our rims (rim_offsets7)"),
                   "skin_bind": brec,
                   "lash_roots_ride_the_band": lrec,
                   "lashes_follow_the_band_cover": frec,
                   "unfolded": urec,
                   "closing_rebuilt": rcrec,
                   "pushed_above_skin_vertices_max_mm": pushed, "cover_stretch": srec,
                   "view_push_vertices_max_mm": vrec,
                   "view_push": ("moved toward the drawing camera along its view ray until %.2f mm in front of the whole "
                                 "smoothed head wherever it carries ink (the ink meant for it, grown by %.1f crop px; every "
                                 "pixel of every triangle traced back to its rest location), at rest, in every expression "
                                 "and at half weight; at most %.1f mm per push; [vertices moved, largest move mm, vertices "
                                 "held at the cap]" % (VIEW_CLEAR_MM, VIEW_INK_GROW_PX, VIEW_PUSH_MAX_MM))
                                if vrec is not None else None}
        if trec is not None:
            rec[nm]["tail_shrunk" if nm == "eyeline" else "lashes_follow_the_shrunk_tail"] = trec
        if fan_rec is not None:
            rec[nm]["lash_fan"] = fan_rec
        if stretch is not None and stroke is not None:
            rec[nm]["lash_strokes"] = stroke[2]
        if bcrec is not None:
            rec[nm]["band_cover"] = bcrec
        if nm == "eyeline" and cfrec is not None:
            rec[nm]["crease_follow_band"] = cfrec
    if with_brow:
        out["brow"], rec["brow"] = build_brow7(vro, Vt, Fs, Vf, z, Dt_rim, Df, nrow, smooth=(Vf_s, Fface_s, Vexp_s, Vexp05_s, F_s),
                                               stretch=stretch, eye_sheets=[out[k] for k in ("eyeline", "eyelash") if k in out])
    return out, rec, z, Fs


def versus_vroid(layers, z, ref):
    """Compare each eye sheet's vertex distances to the head's face skin on the cage (mm) with VRoid's own (ref):
    percentiles of both, the share of vertices keeping 70 percent of VRoid's distance, and the median ratio
    where VRoid's distance is at least 1 mm.
    """
    V, F, pn = z["V"].astype(np.float64), z["F"], z["part_name"].astype(str)
    sF = F[pn == "face"]
    rec = {}
    for nm in ("eyeline", "eyelash"):
        d1 = closest_dist(layers[nm]["V"], V, sF) * H_MM
        d0 = ref[nm]
        far = d0 >= 1.0
        rec[nm] = {"vertex_distance_mm": [round(float(np.percentile(d1, p)), 2) for p in (10, 50, 90, 100)],
                   "vroid_vertex_distance_mm": [round(float(np.percentile(d0, p)), 2) for p in (10, 50, 90, 100)],
                   "share_keeping_70pct": round(float(np.mean(d1 >= 0.7 * d0 - 0.2)), 3),
                   "of_those_ours_median_ratio": round(float(np.median(d1[far] / d0[far])), 2) if far.any() else None}
    return rec


def stretch_p90(V0, F, D):
    """The two singular values, per triangle, of the rest -> expression map in the triangle's plane. Returns
    (larger, smaller, mask of the non-degenerate triangles).
    """
    def fr(P):
        e1, e2 = P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]
        x = e1 / np.maximum(np.linalg.norm(e1, axis=1, keepdims=True), 1e-30)
        n = np.cross(e1, e2)
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
        y = np.cross(n, x)
        return np.stack([np.stack([(e1 * x).sum(1), (e2 * x).sum(1)], 1), np.stack([(e1 * y).sum(1), (e2 * y).sum(1)], 1)], 1)
    A0, A1 = fr(V0), fr(V0 + D)
    ok = np.abs(np.linalg.det(A0)) > 1e-14
    sv = np.linalg.svd(A1[ok] @ np.linalg.inv(A0[ok]), compute_uv=False)
    return sv[:, 0], sv[:, 1], ok


def _polyline_nearest(Q, P):
    """The nearest point on the polyline P (m, 2) for each point of Q (n, 2): returns (arc fraction, distance)."""
    A, AB = P[:-1], P[1:] - P[:-1]
    seg = np.linalg.norm(AB, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    best_d = np.full(len(Q), np.inf)
    best_s = np.zeros(len(Q))
    for k in range(len(A)):
        t = np.clip(((Q - A[k]) @ AB[k]) / max(seg[k] ** 2, 1e-30), 0.0, 1.0)
        d = np.linalg.norm(Q - (A[k] + t[:, None] * AB[k]), axis=1)
        m = d < best_d
        best_d[m], best_s[m] = d[m], (cum[k] + t[m] * seg[k]) / cum[-1]
    return best_s, best_d


def open_U(C, U):
    """The drawn openings as a mask at U x the crop: with OPEN_FINE the marks' opening polygons rasterised at
    that resolution (once, kept in C), otherwise the crop mask C['open'] repeated U times.
    """
    if not OPEN_FINE:
        return np.repeat(np.repeat(C["open"], U, 0), U, 1)
    if "open_U_fine" not in C:
        mk_ = vc.load_marks(C["stem"], frame="crop")
        HU, WU = C["open"].shape[0] * U, C["open"].shape[1] * U
        m_ = np.zeros((HU, WU), bool)
        for s_ in (-1, 1):
            m_ |= vc.poly_mask(np.asarray(mk_["opening"][s_], float) * U, (HU, WU))
        C["open_U_fine"] = m_
    return C["open_U_fine"]


def smooth_crease(aw, img_w, inkc_w, crm, upper, x0, y0, U, okw):
    """Redraw the components of the crease mask crm of one eye window as smooth strokes along the opening's upper
    arc (Gaussian of CREASE_SMOOTH_PX crop px, tapered ends). Changes aw (alpha) and inkc_w (colour) in place;
    returns the support (bool: the redrawn strokes and the drawn fringe) and a record.
    """
    from scipy.ndimage import gaussian_filter1d
    up = np.asarray(upper, float)
    L0 = float(np.linalg.norm(np.diff(up, axis=0), axis=1).sum())
    def _dir(a_, b_):
        v = b_ - a_
        return v / max(float(np.linalg.norm(v)), 1e-9)
    k_ = min(3, len(up) - 1)
    ext = np.vstack([up[0] + _dir(up[k_], up[0]) * 0.6 * L0, up, up[-1] + _dir(up[-1 - k_], up[-1]) * 0.6 * L0])
    Lx = float(np.linalg.norm(np.diff(ext, axis=0), axis=1).sum())
    other = ndimage.binary_dilation((aw > 0.25) & okw & ~ndimage.binary_dilation(crm, iterations=U), iterations=U)
    clab, ncl = ndimage.label(crm, structure=np.ones((3, 3)))
    new_a = np.zeros(aw.shape, np.float32)
    support = np.zeros(aw.shape, bool)
    rec = []
    bw = 0.5
    for c in range(1, ncl + 1):
        comp = clab == c
        core = comp & (aw > 0.5)
        if core.sum() < 4 * U:
            continue
        ys, xs = np.nonzero(core)
        sc_, dc_ = _polyline_nearest(np.stack([(xs + 0.5) / U - 0.5 + x0, (ys + 0.5) / U - 0.5 + y0], 1), ext)
        s_ = sc_ * Lx
        s0, s1 = float(s_.min()), float(s_.max())
        nbin = int(np.ceil((s1 - s0) / bw)) + 1
        b = np.clip(((s_ - s0) / bw).astype(int), 0, nbin - 1)
        din, dout = np.full(nbin, np.nan), np.full(nbin, np.nan)
        for k in np.unique(b):
            m = b == k
            if m.sum() >= 2:
                din[k], dout[k] = np.percentile(dc_[m], 5), np.percentile(dc_[m], 95)
        good = np.isfinite(din)
        if good.sum() < 4:
            continue
        idx = np.arange(nbin)
        din, dout = np.interp(idx, idx[good], din[good]), np.interp(idx, idx[good], dout[good])
        sg = CREASE_SMOOTH_PX / bw
        din_s, dout_s = gaussian_filter1d(din, sg, mode='nearest'), gaussian_filter1d(dout, sg, mode='nearest')
        cm, hw = 0.5 * (din_s + dout_s), 0.5 * np.maximum(dout_s - din_s, 1.0 / U) + 0.5 / U
        dend = np.minimum(idx, idx[-1] - idx) * bw
        hw = hw * np.clip((dend + 0.5 * bw) / CREASE_TIP_PX, 0.0, 1.0)
        yy0, xx0 = np.nonzero(ndimage.binary_dilation(comp, iterations=3 * U))
        sp_, dp_ = _polyline_nearest(np.stack([(xx0 + 0.5) / U - 0.5 + x0, (yy0 + 0.5) / U - 0.5 + y0], 1), ext)
        kf = (sp_ * Lx - s0) / bw
        inside = (kf >= -0.5) & (kf <= nbin - 0.5)
        kc = np.clip(kf, 0, nbin - 1)
        cov = np.clip((np.interp(kc, idx, hw) - np.abs(dp_ - np.interp(kc, idx, cm))) * U + 0.5, 0.0, 1.0) * inside
        ok_ = okw[yy0, xx0] & ~other[yy0, xx0]
        new_a[yy0[ok_], xx0[ok_]] = np.maximum(new_a[yy0[ok_], xx0[ok_]], cov[ok_].astype(np.float32))
        fringe = ndimage.binary_dilation(comp, iterations=2 * U) & (aw > 0.02) & okw & ~other
        support |= fringe | ((new_a > 0.0) & okw & ~other)
        rec.append({"length_crop_px": round(s1 - s0, 1), "width_crop_px_p50": round(float(np.median(dout - din)), 2),
                    "edge_move_crop_px_p95": round(float(np.percentile(np.abs(np.concatenate([din_s - din, dout_s - dout])), 95)), 2)})
    if not support.any():
        return support, rec
    core_all = support & (aw > 0.5) & (new_a > 0.5)
    if core_all.any():
        _, (iy, ix) = ndimage.distance_transform_edt(~core_all, return_indices=True)
        col = img_w[iy, ix]
        col = np.where(core_all[..., None], img_w, col)
    else:
        col = img_w
    put = support & (new_a > 0.02)
    inkc_w[put] = col[put]
    aw[support] = np.where(new_a[support] > 0.02, new_a[support], 0.025)
    return support, rec


def ink_classes(C, mk):
    """Split each eye window's drawn ink (4 x crop) between the sheets: the band along the opening's
    upper arc, the lower lid ink and the crease go to the eyeline sheet, the lashes past the band (and
    their roots in it) to the eyelash sheet. Returns bool masks line_m, lash_m, crease_m, eye_m (the
    eye's own pixels) and a record.
    """
    import vroidfit_lines as vl
    U = vl.U
    H, W = C["H"], C["W"]
    a = C["ink_a"]
    line_m = np.zeros((H * U, W * U), bool)
    lash_m = np.zeros_like(line_m)
    crease_m = np.zeros_like(line_m)
    eye_m = np.zeros_like(line_m)
    rec = {}
    outl = ndimage.zoom(C["outline"], U, order=0).astype(bool)
    p19 = np.asarray(Image.open(vc.M1 / f"{C['stem']}_parse19.png")) if "stem" in C else None
    build_labels = LASH_STROKE and "lash_tip_lab" not in C
    build_cover = BAND_COVER and "band_cls" not in C
    if build_cover:
        C["band_cls"] = np.zeros((H * U, W * U), bool)
        C["low_cls"] = np.zeros((H * U, W * U), bool)
    if build_labels:
        C["lash_tip_lab"] = np.zeros((H * U, W * U), np.int16)
        C["lash_info"] = []
    for sd, wn in ((-1, "eye_L"), (1, "eye_R")):
        x0, y0, x1, y1 = C["rec"]["windows"][wn]
        sl = (slice(y0 * U, y1 * U), slice(x0 * U, x1 * U))
        aw = a[sl]
        op = np.asarray(mk["opening"][sd], float)
        ow = float(np.ptp(op[:, 0]))
        openw = open_U(C, U)[y0 * U:y1 * U, x0 * U:x1 * U]
        near_eye = ndimage.distance_transform_edt(~openw) <= 0.5 * ow * U
        face_w = np.ones_like(openw) if p19 is None else np.repeat(np.repeat(
            np.isin(p19[y0:y1, x0:x1], FACE_CLASSES), U, 0), U, 1)
        okw = near_eye & face_w & ~outl[sl] & ~openw
        ink = (aw > 0.02) & okw
        real_w = None
        if INK_MIN_DROP is not None and C.get("skin") is not None:
            LWf = np.array([0.299, 0.587, 0.114], np.float32)
            drop_w = (C["skin"][sl] @ LWf) - (C["img"][sl] @ LWf)
            core_w = (aw > 0.02) & okw & (drop_w >= INK_MIN_DROP)
            real_w = core_w | (ndimage.binary_dilation(core_w, iterations=int(round(INK_CORE_PX * U))) & (aw > 0.02))
            del drop_w, core_w
        yy, xx = np.nonzero(ink)
        Q = np.stack([(xx + 0.5) / U - 0.5 + x0, (yy + 0.5) / U - 0.5 + y0], 1)
        ya, xa = np.nonzero(okw)
        Qa = np.stack([(xa + 0.5) / U - 0.5 + x0, (ya + 0.5) / U - 0.5 + y0], 1)
        i0, i1 = int(np.argmin(op[:, 0])), int(np.argmax(op[:, 0]))
        n = len(op)
        arc_a = op[[(i0 + k) % n for k in range(((i1 - i0) % n) + 1)]]
        arc_b = op[[(i1 + k) % n for k in range(((i0 - i1) % n) + 1)]][::-1]
        upper, lower = (arc_a, arc_b) if arc_a[:, 1].mean() < arc_b[:, 1].mean() else (arc_b, arc_a)
        arc_len = float(np.linalg.norm(np.diff(upper, axis=0), axis=1).sum())
        su, du = _polyline_nearest(Q, upper)
        _, dlo = _polyline_nearest(Q, lower)
        is_low = dlo < du
        nb = 60
        sa, da = _polyline_nearest(Qa, upper)
        _, dla = _polyline_nearest(Qa, lower)
        upa = da < dla
        heavy_a = aw[ya, xa] > 0.5
        ba = np.clip((sa * nb).astype(int), 0, nb - 1)
        b_ = np.clip((su * nb).astype(int), 0, nb - 1)
        t = np.full(nb, np.nan)
        for k in range(nb):
            m = upa & (ba == k) & (da < BAND_MAX_PX)
            if heavy_a[m].sum() < 4:
                continue
            dk, hk = da[m], heavy_a[m]
            started, end = False, np.nan
            for e in np.arange(0.0, BAND_MAX_PX, 0.5):
                sel = (dk >= e) & (dk < e + 0.5)
                if sel.sum() == 0:
                    continue
                full = hk[sel].mean() >= 0.5
                if full:
                    started, end = True, e + 0.5
                elif started or e >= 2.0:
                    break
            t[k] = end
        if np.isfinite(t).any():
            idx = np.arange(nb)
            good = np.isfinite(t)
            t = np.interp(idx, idx[good], t[good])
            t = ndimage.median_filter(t, size=9, mode="nearest")
        else:
            t = np.zeros(nb)
        tb = t[b_] + BAND_MARGIN_PX
        band = ~is_low & (du <= tb)
        B = np.zeros(aw.shape, bool)
        B[yy[band], xx[band]] = True
        crm0 = (aw > 0.25) & okw
        if CREASE_OPEN_PX:
            k_ = max(1, int(round(CREASE_OPEN_PX * U)))
            yk_, xk_ = np.ogrid[-k_:k_ + 1, -k_:k_ + 1]
            crm0 = ndimage.binary_opening(crm0, structure=(yk_ * yk_ + xk_ * xk_) <= k_ * k_)
        lab, nl = ndimage.label(crm0, structure=np.ones((3, 3)))
        touch = np.unique(lab[ndimage.binary_dilation(B & (aw > 0.25), iterations=int(round(1.5 * U)))])
        cr = np.zeros(nl + 1, bool)
        yl_, xl_ = np.nonzero(lab > 0)
        if len(yl_):
            Ql = np.stack([(xl_ + 0.5) / U - 0.5 + x0, (yl_ + 0.5) / U - 0.5 + y0], 1)
            sl_, dl_ = _polyline_nearest(Ql, upper)
            _, dll = _polyline_nearest(Ql, lower)
            ids = lab[yl_, xl_]
            for c in range(1, nl + 1):
                if c in touch:
                    continue
                m = ids == c
                if m.sum() < 4 or (dll[m] < dl_[m]).mean() > 0.5:
                    continue
                along = float(np.ptp(sl_[m])) * arc_len
                radial = float(np.ptp(dl_[m]))
                if along >= CREASE_MIN_PX and along >= 2.0 * radial:
                    cr[c] = True
        crease_w = ndimage.binary_dilation(cr[lab], iterations=2) & ink
        if CREASE_SMOOTH_PX:
            key_ = "crease_smooth_" + wn
            if key_ not in C:
                C[key_] = smooth_crease(aw, C["img"][sl], C["ink_c"][sl], cr[lab], upper, x0, y0, U, okw)
            crease_w = crease_w | C[key_][0]
        up_pts = ~is_low & ~crease_w[yy, xx]
        band = up_pts & (du <= tb)
        strand = up_pts & (du > tb)
        low = is_low & ~crease_w[yy, xx]
        faint_dropped = None
        if real_w is not None:
            faint_dropped = round(float(((low | strand) & ~real_w[yy, xx]).sum()) / U / U, 1)
            low = low & real_w[yy, xx]
            strand = strand & real_w[yy, xx]
        if BAND_COVER:
            import vroidfit_bandcover as vbc
            lw_all = np.zeros(aw.shape, bool)
            lw_all[yy[low], xx[low]] = True
            lab_lw, _ = ndimage.label(lw_all, structure=np.ones((3, 3)))
            Bd = np.zeros(aw.shape, bool)
            Bd[yy[band], xx[band]] = True
            joined = np.unique(lab_lw[ndimage.binary_dilation(Bd, iterations=U) & (lab_lw > 0)])
            far_iso = (dlo > vbc.LOW_REACH_PX) & ~np.isin(lab_lw[yy, xx], joined)
            if LOW_WHOLE:
                ids_ = lab_lw[yy, xx]
                nmax = int(ids_.max()) if len(ids_) else 0
                dmin = np.full(nmax + 1, np.inf)
                np.minimum.at(dmin, ids_, dlo)
                far_iso = (dmin[ids_] > vbc.LOW_REACH_PX) & ~np.isin(ids_, joined)
            low = low & ~far_iso
        L = np.zeros(aw.shape, bool)
        S_ = np.zeros(aw.shape, bool)
        L[yy[band | low], xx[band | low]] = True
        S_[yy[strand], xx[strand]] = True
        ink7 = None
        if INK7:
            lum_w = C["img"][sl] @ np.array([0.299, 0.587, 0.114], np.float32)
            dark_w = (aw >= 0.5) & (lum_w < LASH_DARK)
            band_m = np.zeros(aw.shape, bool)
            band_m[yy[band], xx[band]] = True
            near_b = ndimage.binary_dilation(band_m, iterations=int(round(2.0 * U)))
            cl, ncl = ndimage.label(S_ & dark_w, structure=np.ones((3, 3)))
            keep_c, small_c, lens = [], [], []
            for c in range(1, ncl + 1):
                cy_, cx_ = np.nonzero(cl == c)
                if len(cy_) < 2:
                    small_c.append(c)
                    continue
                P2 = np.stack([cx_, cy_], 1).astype(np.float64) / U
                P2 = P2 - P2.mean(0)
                ax_ = np.linalg.svd(P2, full_matrices=False)[2][0]
                length = float(np.ptp(P2 @ ax_))
                if length >= LASH_MIN_PX and near_b[cy_, cx_].any():
                    keep_c.append(c)
                    lens.append(round(length, 1))
                else:
                    small_c.append(c)
            inner_moved = None
            if INNER_LASH_TO_LINE is not None and keep_c:
                mid_ = 0.5 * (np.asarray(mk["opening"][-1], float)[:, 0].mean() + np.asarray(mk["opening"][1], float)[:, 0].mean())
                ic_ = op[int(np.argmin(np.abs(op[:, 0] - mid_)))]
                icU_ = (ic_ - np.array([x0, y0]) + 0.5) * U - 0.5
                moved_c = []
                for c in keep_c:
                    cy_, cx_ = np.nonzero(cl == c)
                    if float(np.min(np.abs(cx_ - icU_[0]))) / U <= INNER_LASH_TO_LINE * float(np.ptp(op[:, 0])):
                        moved_c.append(c)
                if moved_c:
                    lens = [l_ for c, l_ in zip(keep_c, lens) if c not in moved_c]
                    keep_c = [c for c in keep_c if c not in moved_c]
                    mv_ = np.isin(cl, moved_c)
                    grown_ = mv_.copy()
                    for _ in range(int(round(3.0 * U))):
                        grown_ = ndimage.binary_dilation(grown_) & (aw > 0.02) & ~openw
                    L |= ndimage.binary_dilation(grown_, iterations=U) & (aw > 0.02) & ~openw
                    S_ = S_ & ~ndimage.binary_dilation(grown_, iterations=U)
                inner_moved = [len(moved_c), round(float(np.isin(cl, moved_c).sum()) / U / U, 1) if moved_c else 0.0]
            core = np.isin(cl, keep_c) if keep_c else np.zeros(aw.shape, bool)
            allink = (aw > 0.02) & near_eye & ~openw
            if real_w is not None:
                allink = allink & (real_w | ~okw)
            g_ = core.copy()
            for _ in range(int(round(3.0 * U))):
                g_ = ndimage.binary_dilation(g_) & allink
            S_new = (S_ | allink) & ndimage.binary_dilation(g_, iterations=int(round(1.0 * U))) & ~openw
            small = S_ & ~S_new & ndimage.binary_dilation(np.isin(cl, small_c), iterations=int(round(0.5 * U))) if small_c else np.zeros(aw.shape, bool)
            small_on_line = small & ndimage.binary_dilation(band_m, iterations=int(round(3.0 * U)))
            L |= small_on_line
            if build_labels:
                corelab = np.where(np.isin(cl, keep_c), cl, 0)
                _, (iy_, ix_) = ndimage.distance_transform_edt(corelab == 0, return_indices=True)
                tip_w = np.where(S_new, corelab[iy_, ix_], 0)
                del iy_, ix_
                for c in keep_c:
                    m = tip_w == c
                    if not m.any():
                        continue
                    gid = len(C["lash_info"]) + 1
                    by_, bx_ = np.nonzero(m & near_b)
                    solid = m & (aw >= 0.6)
                    colr = np.median(C["img"][sl][solid if solid.sum() >= 4 else m], axis=0)
                    C["lash_info"].append({"window": wn, "colour": [float(v) for v in colr],
                                           "base_crop": ([float((bx_.mean() + 0.5) / U - 0.5 + x0), float((by_.mean() + 0.5) / U - 0.5 + y0)]
                                                         if len(by_) else None),
                                           "px_at_crop": round(float(m.sum()) / U / U, 1)})
                    C["lash_tip_lab"][sl][m] = gid
            ink7 = {"lashes": len(keep_c), "lash_lengths_crop_px": sorted(lens, reverse=True)[:12], "inner_lashes_to_line": inner_moved,
                    "dark_specks": len(small_c), "dark_speck_px_flat_on_eyeline_at_crop": round(float(small_on_line.sum()) / U / U, 1),
                    "dark_speck_px_left_on_the_skin_at_crop": round(float((small & ~small_on_line).sum()) / U / U, 1),
                    "light_specks_dropped_px_at_crop": round(float((S_ & ~S_new & ~small).sum()) / U / U, 1)}
            S_ = S_new
        root = ndimage.binary_dilation(S_, iterations=int(round(ROOT_PX * U))) & L & (aw >= ROOT_A)
        Lband = np.zeros(aw.shape, bool)
        Lband[yy[band], xx[band]] = True
        slab, ns = ndimage.label(S_, structure=np.ones((3, 3)))
        near_band = ndimage.binary_dilation(Lband, iterations=int(round(2.0 * U)))
        cor = Image.new("L", (aw.shape[1], aw.shape[0]), 0)
        dcor = ImageDraw.Draw(cor)
        upU = (upper - np.array([x0, y0]) + 0.5) * U - 0.5
        n_cor = 0
        for c in range(1, ns + 1):
            by, bx = np.nonzero((slab == c) & near_band)
            if len(by) < 2:
                continue
            cx_, cy_ = float(bx.mean()), float(by.mean())
            j = int(np.argmin(np.linalg.norm(upU - np.array([cx_, cy_]), axis=1)))
            tx_, ty_ = float(upU[j, 0]), float(upU[j, 1])
            wdt = max(2, int(round(np.sqrt(len(by)))))
            if INK7:
                dv = np.array([tx_ - cx_, ty_ - cy_])
                if np.linalg.norm(dv) > 1e-6:
                    pv = np.array([-dv[1], dv[0]]) / np.linalg.norm(dv)
                    wdt = max(2, int(round(float(np.ptp(np.stack([bx, by], 1) @ pv)) + 1.0)))
            dcor.line([(cx_, cy_), (tx_, ty_)], fill=255, width=wdt)
            n_cor += 1
        corridor = (np.asarray(cor) > 0) & Lband & ((aw > 0.02) if INK7 else (aw >= ROOT_A))
        root |= corridor
        if CREASE_ON == "eyeline":
            L |= crease_w
        if build_cover:
            lw_ = np.zeros(aw.shape, bool)
            lw_[yy[low], xx[low]] = True
            C["band_cls"][sl] |= Lband & (aw > 0.25)
            C["low_cls"][sl] |= lw_ & (aw > 0.25)
        line_m[sl] |= L
        lash_m[sl] |= S_ | root
        crease_m[sl] |= crease_w
        eye_m[sl] |= okw
        rec[wn] = {"band_thickness_crop_px": [round(float(v), 2) for v in np.percentile(t, (10, 50, 90))],
                   "strands": int(ns), "root_corridors": int(n_cor), "ink7": ink7,
                   "px_at_crop": {k: round(float(v.sum()) / U / U, 1) for k, v in
                                  (("band_and_lower", L), ("strands", S_), ("roots_on_both", root), ("crease", crease_w))}}
        if CREASE_SMOOTH_PX and ("crease_smooth_" + wn) in C:
            rec[wn]["crease_smooth"] = {"px": CREASE_SMOOTH_PX, "tip_px": CREASE_TIP_PX, "strokes": C["crease_smooth_" + wn][1]}
        if faint_dropped is not None:
            rec[wn]["faint_lower_and_strand_px_left_on_the_skin_at_crop"] = faint_dropped
            rec[wn]["ink_min_drop"] = [INK_MIN_DROP, INK_CORE_PX]
    return line_m, lash_m, crease_m, eye_m, rec


def band_side_U(C, U):
    """Mask (U x the crop) of the pixels, inside each eye window, nearer the band's ink (C['band_cls']) than the
    lower pieces' (C['low_cls']); a window without lower pieces is all band side.
    """
    HU, WU = C["open"].shape[0] * U, C["open"].shape[1] * U
    out = np.zeros((HU, WU), bool)
    for wn in ("eye_L", "eye_R"):
        x0, y0, x1, y1 = C["rec"]["windows"][wn]
        sw = (slice(y0 * U, y1 * U), slice(x0 * U, x1 * U))
        b_, l_ = C["band_cls"][sw], C["low_cls"][sw]
        if not b_.any():
            continue
        if not l_.any():
            out[sw] = True
            continue
        out[sw] = ndimage.distance_transform_edt(~b_) < ndimage.distance_transform_edt(~l_)
    return out


def upper_side_U(C, U):
    """Mask (U x the crop) of the pixels, inside each eye window, nearer the drawn opening's upper arc than its
    lower arc (the arcs split at the opening's x-extremes).
    """
    HU, WU = C["open"].shape[0] * U, C["open"].shape[1] * U
    out = np.zeros((HU, WU), bool)
    mk_ = vc.load_marks(C["stem"], frame="crop")
    for wn in ("eye_L", "eye_R"):
        x0, y0, x1, y1 = C["rec"]["windows"][wn]
        op_ = np.asarray(mk_["opening"][-1 if wn == "eye_L" else 1], float)
        i0_, i1_ = int(np.argmin(op_[:, 0])), int(np.argmax(op_[:, 0]))
        n_ = len(op_)
        arc_a = op_[[(i0_ + k) % n_ for k in range(((i1_ - i0_) % n_) + 1)]]
        arc_b = op_[[(i1_ + k) % n_ for k in range(((i0_ - i1_) % n_) + 1)]]
        up_, lo_ = (arc_a, arc_b) if arc_a[:, 1].mean() < arc_b[:, 1].mean() else (arc_b, arc_a)
        hh_, ww_ = (y1 - y0) * U, (x1 - x0) * U

        def arc_dist(arc):
            seg = [np.linspace(arc[k], arc[k + 1], max(2, int(np.ceil(np.linalg.norm(arc[k + 1] - arc[k]) * 4 * U))))
                   for k in range(len(arc) - 1)]
            pts = (np.concatenate(seg) - np.array([x0, y0]) + 0.5) * U - 0.5
            m_ = np.ones((hh_, ww_), bool)
            m_[np.clip(np.round(pts[:, 1]).astype(int), 0, hh_ - 1), np.clip(np.round(pts[:, 0]).astype(int), 0, ww_ - 1)] = False
            return ndimage.distance_transform_edt(m_)
        out[y0 * U:y1 * U, x0 * U:x1 * U] = arc_dist(up_) < arc_dist(lo_)
    return out


def inner_strip(C, U, skin_open=None):
    """Mask (U x the crop) of the drawn lines just inside the drawn openings, for the eyeline sheet: dark pixels
    (luminance < 0.6) within EDGE_OPAQUE_PX of the opening's edge and, with skin_open (skin_in_opening), up to
    INNER_SKIN_MAX_PX inside where the skin lies in front at rest.
    """
    import vroidfit_lines as vl
    openU = open_U(C, U)
    out = np.zeros_like(openU)
    for wn in ("eye_L", "eye_R"):
        x0, y0, x1, y1 = C["rec"]["windows"][wn]
        sw = (slice(y0 * U, y1 * U), slice(x0 * U, x1 * U))
        din = ndimage.distance_transform_edt(openU[sw])
        lum = C["img"][sw] @ vl.LW.astype(np.float32)
        rim_px = EDGE_OPAQUE_PX * U
        if EDGE_OPAQUE_UPPER_PX is not None and "stem" in C:
            op_ = np.asarray(vc.load_marks(C["stem"], frame="crop")["opening"][-1 if wn == "eye_L" else 1], float)
            i0_, i1_ = int(np.argmin(op_[:, 0])), int(np.argmax(op_[:, 0]))
            n_ = len(op_)
            arc_a = op_[[(i0_ + k) % n_ for k in range(((i1_ - i0_) % n_) + 1)]]
            arc_b = op_[[(i1_ + k) % n_ for k in range(((i0_ - i1_) % n_) + 1)]]
            up_, lo_ = (arc_a, arc_b) if arc_a[:, 1].mean() < arc_b[:, 1].mean() else (arc_b, arc_a)
            hh_, ww_ = din.shape

            def arc_dist(arc):
                seg = [np.linspace(arc[k], arc[k + 1], max(2, int(np.ceil(np.linalg.norm(arc[k + 1] - arc[k]) * 4 * U))))
                       for k in range(len(arc) - 1)]
                pts = (np.concatenate(seg) - np.array([x0, y0]) + 0.5) * U - 0.5
                m_ = np.ones((hh_, ww_), bool)
                xi_ = np.clip(np.round(pts[:, 0]).astype(int), 0, ww_ - 1)
                yi_ = np.clip(np.round(pts[:, 1]).astype(int), 0, hh_ - 1)
                m_[yi_, xi_] = False
                return ndimage.distance_transform_edt(m_)
            rim_px = np.where(arc_dist(up_) < arc_dist(lo_), EDGE_OPAQUE_UPPER_PX * U, EDGE_OPAQUE_PX * U)
        out[sw] = openU[sw] & (din <= rim_px) & (lum < 0.6)
        if skin_open is not None:
            out[sw] |= openU[sw] & skin_open[sw] & (din <= INNER_SKIN_MAX_PX * U) & (lum < 0.6)
    return out


def _depth_U(xy, z, F, H, W, U, fid_out=False):
    """The front-most camera z per pixel at U x the crop (float32, -inf where no face covers the pixel); fid_out:
    also the row in F of the front-most face (-1: none).
    """
    P = (xy + 0.5) * U
    D = np.full((H * U, W * U), -np.inf, np.float32)
    I = np.full((H * U, W * U), -1, np.int32) if fid_out else None
    for i_f, f in enumerate(F):
        (xa, ya), (xb, yb), (xc, yc) = P[f]
        area = (xb - xa) * (yc - ya) - (yb - ya) * (xc - xa)
        if abs(area) < 1e-9:
            continue
        x0, x1 = max(int(np.floor(min(xa, xb, xc))), 0), min(int(np.ceil(max(xa, xb, xc))), W * U - 1)
        y0, y1 = max(int(np.floor(min(ya, yb, yc))), 0), min(int(np.ceil(max(ya, yb, yc))), H * U - 1)
        if x1 < x0 or y1 < y0:
            continue
        X, Y = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        wa = ((xb - X) * (yc - Y) - (yb - Y) * (xc - X)) / area
        wb = ((X - xa) * (yc - ya) - (Y - ya) * (xc - xa)) / area
        wc = 1 - wa - wb
        ins = (wa >= 0) & (wb >= 0) & (wc >= 0)
        zz = (wa * z[f[0]] + wb * z[f[1]] + wc * z[f[2]]).astype(np.float32)
        sub = D[y0:y1 + 1, x0:x1 + 1]
        upd = ins & (zz > sub)
        sub[upd] = zz[upd]
        if fid_out:
            I[y0:y1 + 1, x0:x1 + 1][upd] = i_f
    return (D, I) if fid_out else D


def skin_in_opening(asm_z, pose, C, U):
    """The pixels (U x crop) inside the drawn eye openings where the smoothed head's front-most surface at rest
    is skin (any part but the eyeballs).
    """
    from vroidfit_tex_util import project_np
    from vroidfit_render import subdivide_skin
    Vh, Fh, Ph, _ = subdivide_skin(asm_z["V"].astype(np.float64), asm_z["F"], asm_z["part"])
    pn = asm_z["part_name"].astype(str)
    eye_codes = np.unique(asm_z["part"][np.isin(pn, ("eye_L", "eye_R"))])
    xy, Vc = project_np(Vh.astype(np.float32), pose)
    xy = xy.astype(np.float64)
    c = xy[Fh].mean(1)
    win = np.zeros(len(Fh), bool)
    for wn in ("eye_L", "eye_R"):
        x0, y0, x1, y1 = C["rec"]["windows"][wn]
        win |= (c[:, 0] > x0 - 8) & (c[:, 0] < x1 + 8) & (c[:, 1] > y0 - 8) & (c[:, 1] < y1 + 8)
    sel = np.nonzero(win)[0]
    _, I = _depth_U(xy, Vc[:, 2].astype(np.float64), Fh[sel], C["H"], C["W"], U, fid_out=True)
    skin = np.zeros(I.shape, bool)
    ok = I >= 0
    skin[ok] = ~np.isin(Ph[sel][I[ok]], eye_codes)
    del I
    openU = open_U(C, U)
    return openU & skin


def _skeleton_path(skel, start=None):
    """The longest 8-connected path of a skeleton (two breadth-first sweeps): (ys, xs) in order. With
    start (y, x), a skeleton pixel: the path from the skeleton pixel farthest from it (graph
    steps) back to it, in that order.
    """
    from collections import deque
    ys, xs = np.nonzero(skel)
    if len(ys) == 0:
        return ys, xs
    idx = -np.ones(skel.shape, np.int64)
    idx[ys, xs] = np.arange(len(ys))
    nb = [[] for _ in range(len(ys))]
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            yy, xx = ys + dy, xs + dx
            ok = (yy >= 0) & (yy < skel.shape[0]) & (xx >= 0) & (xx < skel.shape[1])
            j = np.full(len(ys), -1, np.int64)
            j[ok] = idx[yy[ok], xx[ok]]
            for a_ in np.nonzero(j >= 0)[0]:
                nb[a_].append(int(j[a_]))

    def sweep(s):
        prev = {s: -1}
        dist = {s: 0}
        q = deque([s])
        while q:
            u = q.popleft()
            for v in nb[u]:
                if v not in dist:
                    dist[v] = dist[u] + 1
                    prev[v] = u
                    q.append(v)
        far = max(dist, key=dist.get)
        return far, prev

    if start is not None:
        a_ = int(idx[start[0], start[1]])
    else:
        a_, _ = sweep(0)
    b_, prev = sweep(a_)
    path = []
    n = b_
    while n != -1:
        path.append(n)
        n = prev[n]
    return ys[path], xs[path]


STROKE_DRAWN_SMOOTH_U = 0.7
STROKE_DRAWN_CORE = 0.6

def drawn_lash_alpha(Rk, a):
    """Alpha of one drawn lash (4 x crop) from its own pixels Rk and the drawing's ink alpha a: the drawing's
    alpha, smoothed, with the enclosed holes of its core (alpha >= STROKE_DRAWN_CORE) filled at 1 and the
    crumbs away from its largest piece removed. Returns (alpha, holes).
    """
    a_k = np.where(Rk, a, 0.0).astype(np.float32)
    raw = a_k >= STROKE_DRAWN_CORE
    if not raw.any():
        return np.zeros_like(a_k), np.zeros(a_k.shape, bool)
    B = ndimage.binary_fill_holes(raw)
    lb, n = ndimage.label(B, structure=np.ones((3, 3)))
    if n > 1:
        sz = ndimage.sum(B, lb, range(1, n + 1))
        B = lb == (1 + int(np.argmax(sz)))
    holes = B & ~raw
    out = ndimage.gaussian_filter(a_k, STROKE_DRAWN_SMOOTH_U) if STROKE_DRAWN_SMOOTH_U > 0 else a_k.copy()
    out[holes] = 1.0
    out[~ndimage.binary_dilation(B, iterations=6)] = 0.0
    return out, holes


def lash_strokes_uv(V, F, UV, pose, tip_lab, info, ink_a, open_U, H, W, U, band_U=None, Dh=None, ink_c=None):
    """Redraw each lash as one stroke on the eyelash sheet's texture (TEX): the texels it projects onto
    -> medial axis -> smooth centre line and half width, tip to root, the root continued into the
    band, rasterised in the lash's ink colour. Returns alpha (h, w), rgb (h, w, 3), the inked texels'
    projection (4 x crop), a record.
    """
    from vroidfit_tex_util import project_np, raster_uv
    from skimage.morphology import medial_axis
    from scipy.interpolate import splprep, splev
    from scipy.spatial import cKDTree
    w, h = TEX
    uvf = UV[F].copy()
    uvf[..., 1] = 1.0 - uvf[..., 1]
    uvs = uvf.copy()
    uvs[..., 1] = uvs[..., 1] * (h / w) + (1 - h / w)
    fid_sq, bary_sq = raster_uv(uvs, w)
    fid, bary = fid_sq[:h], bary_sq[:h]
    del fid_sq, bary_sq
    hit = fid >= 0
    ys, xs = np.nonzero(hit)
    Pt = (bary[hit][:, :, None] * V[F[fid[hit]]]).sum(1)
    txy, tV = project_np(Pt.astype(np.float32), pose)
    fx = (txy[:, 0] + 0.5) * U - 0.5
    fy = (txy[:, 1] + 0.5) * U - 0.5
    tz = tV[:, 2].astype(np.float64)
    xy, Vc = project_np(V.astype(np.float32), pose)
    fn = np.cross(Vc[F[:, 1]] - Vc[F[:, 0]], Vc[F[:, 2]] - Vc[F[:, 0]])
    nz = fn[:, 2] / np.maximum(np.linalg.norm(fn, axis=1), 1e-12)
    Ds = _depth_U(xy.astype(np.float64), Vc[:, 2].astype(np.float64), F, H, W, U)
    cxi = np.clip(np.round(fx).astype(int), 0, W * U - 1)
    cyi = np.clip(np.round(fy).astype(int), 0, H * U - 1)
    front = (tz >= Ds[cyi, cxi] - OCC_MM / H_MM) & (np.abs(nz[fid[hit]]) > 0.05)
    del Ds
    lab_t = tip_lab[cyi, cxi]
    a_t = ink_a[cyi, cxi]
    idx_map = -np.ones((h, w), np.int64)
    idx_map[ys, xs] = np.arange(len(ys))
    alpha = np.zeros((h, w), np.float32)
    rgb = np.zeros((h, w, 3), np.float32)
    proj = np.zeros((H * U, W * U), bool)
    near_sheet = ndimage.binary_dilation(hit, iterations=2)
    bx0, bx1 = int(cxi.min()), int(cxi.max()) + 1
    by0, by1 = int(cyi.min()), int(cyi.max()) + 1
    dop = ndimage.distance_transform_edt(~open_U[by0:by1, bx0:bx1]).astype(np.float32)
    dmap = np.zeros((h, w), np.float32)
    dmap[ys, xs] = dop[cyi - by0, cxi - bx0]
    del dop
    wm = ndimage.gaussian_filter(hit.astype(np.float32), 4.0)
    dsm = ndimage.gaussian_filter(dmap, 4.0) / np.maximum(wm, 1e-6)
    gy_, gx_ = np.gradient(dsm)
    gn = np.hypot(gx_, gy_)
    gdir = np.stack([-gx_ / np.maximum(gn, 1e-9), -gy_ / np.maximum(gn, 1e-9)], -1)
    gok = hit & (wm > 0.5) & (gn > 1e-4)
    del dmap, dsm, gy_, gx_, gn, wm
    turn = np.radians(STROKE_TURN_DEG_PER_TX) * 0.5
    objs = ndimage.find_objects(tip_lab) if STROKE_DRAWN else None
    solid_t = None
    if STROKE_DRAWN:
        solid_t = np.zeros((h, w), bool)
        solid_t[ys, xs] = ink_a[cyi, cxi] > 0.5
    recs = []
    for k, inf in enumerate(info, start=1):
        sel = front & (lab_t == k) & (a_t > 0.5)
        r = {"lash": k, "window": inf["window"], "drawn_px_at_crop": inf["px_at_crop"], "tip_texels": int(sel.sum())}
        if sel.sum() < 20:
            r["skipped"] = "under 20 texels on the sheet"
            recs.append(r)
            continue
        y0, y1 = max(int(ys[sel].min()) - 8, 0), min(int(ys[sel].max()) + 9, h)
        x0, x1 = max(int(xs[sel].min()) - 8, 0), min(int(xs[sel].max()) + 9, w)
        Fk = np.zeros((y1 - y0, x1 - x0), bool)
        Fk[ys[sel] - y0, xs[sel] - x0] = True
        Fk = ndimage.binary_closing(Fk, structure=np.ones((3, 3)), iterations=2)
        Fk = ndimage.binary_fill_holes(Fk)
        lb, nlb = ndimage.label(Fk, structure=np.ones((3, 3)))
        if nlb > 1:
            sz = ndimage.sum(Fk, lb, range(1, nlb + 1))
            Fk = lb == (1 + int(np.argmax(sz)))
            r["tip_pieces_on_the_sheet"] = int(nlb)
        a_drawn = None
        if STROKE_DRAWN and k - 1 < len(objs) and objs[k - 1] is not None:
            sy0, sx0 = max(objs[k - 1][0].start - 6, 0), max(objs[k - 1][1].start - 6, 0)
            sy1, sx1 = min(objs[k - 1][0].stop + 6, H * U), min(objs[k - 1][1].stop + 6, W * U)
            cov, holes = drawn_lash_alpha(tip_lab[sy0:sy1, sx0:sx1] == k, ink_a[sy0:sy1, sx0:sx1])
            if band_U is not None:
                cov[band_U[sy0:sy1, sx0:sx1]] = 0.0
            Nk = ndimage.binary_dilation(Fk, iterations=STROKE_DRAWN_NEIGH_TX)
            gi_w = idx_map[y0:y1, x0:x1]
            ok_w = Nk & (gi_w >= 0)
            gi_ok = gi_w[ok_w]
            crd = [fy[gi_ok] - sy0, fx[gi_ok] - sx0]
            a_drawn = np.zeros(Fk.shape, np.float32)
            a_ = ndimage.map_coordinates(cov, crd, order=1, mode="constant", cval=0.0)
            ramp = np.clip((a_ - 0.5) / (STROKE_DRAWN_CORE - 0.5), 0.0, 1.0)
            a_ = np.where(front[gi_ok], a_, a_ * ramp)
            a_drawn[ok_w] = a_
            rgb_drawn = np.zeros(Fk.shape + (3,), np.float32)
            rgb_drawn[:] = np.asarray(inf["colour"], np.float32)
            if ink_c is not None:
                in_hole = ndimage.map_coordinates(holes.astype(np.float32), crd, order=1, mode="constant", cval=0.0) >= 0.5
                ci = np.stack([ndimage.map_coordinates(ink_c[sy0:sy1, sx0:sx1, c], crd, order=1, mode="nearest") for c in range(3)], 1)
                ci[in_hole] = np.asarray(inf["colour"], np.float32)
                rgb_drawn[ok_w] = ci
            r["drawn_outline"] = {"texels_inked": int((a_drawn > 0.5).sum()), "front_footprint_texels": int(Fk.sum())}
        skel, dist = medial_axis(Fk, return_distance=True)
        sy_, sx_ = np.nonzero(skel)
        if len(sy_) < 6:
            r["skipped"] = "medial axis under 6 texels"
            recs.append(r)
            continue
        base = np.asarray(inf["base_crop"], float) if inf.get("base_crop") else None
        gi = idx_map[sy_ + y0, sx_ + x0]
        start = None
        if base is not None and (gi >= 0).any():
            g_ = np.maximum(gi, 0)
            dd = np.hypot((fx[g_] + 0.5) / U - 0.5 - base[0], (fy[g_] + 0.5) / U - 0.5 - base[1])
            dd[gi < 0] = np.inf
            j0 = int(np.argmin(dd))
            start = (int(sy_[j0]), int(sx_[j0]))
        py, px = _skeleton_path(skel, start=start)
        if len(py) < 6:
            r["skipped"] = "axis path under 6 texels"
            recs.append(r)
            continue
        hw_p = dist[py, px].astype(np.float64)
        py, px = py + y0, px + x0
        if start is None:
            e0, e1 = idx_map[py[0], px[0]], idx_map[py[-1], px[-1]]
            if e0 >= 0 and e1 >= 0 and fy[e0] > fy[e1]:
                py, px, hw_p = py[::-1], px[::-1], hw_p[::-1]
        if band_U is not None:
            ii_ = idx_map[py, px]
            onb = np.zeros(len(py), bool)
            okk = ii_ >= 0
            onb[okk] = band_U[cyi[ii_[okk]], cxi[ii_[okk]]]
            onb[: max(3, len(py) // 3)] = False
            if onb.any():
                cut = int(np.argmax(onb)) + 1
                r["axis_cut_at_the_band"] = round(cut / len(py), 3)
                py, px, hw_p = py[:cut], px[:cut], hw_p[:cut]
        pts = np.stack([px, py], 1).astype(np.float64)
        keep_ = np.concatenate([[True], np.any(np.diff(pts, axis=0) != 0, axis=1)])
        pts, hw_p = pts[keep_], hw_p[keep_]
        if len(pts) < 4:
            r["skipped"] = "axis to the band under 4 texels"
            recs.append(r)
            continue
        seg0 = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))
        u0 = np.concatenate([[0.0], np.cumsum(seg0)])
        Lp = float(u0[-1])
        u0 = u0 / max(Lp, 1e-9)
        wts = np.ones(len(u0))
        wts[: max(2, len(u0) // 20)] = 4.0
        wts[-max(2, len(u0) // 20):] = 4.0
        for deg in (3, 4):
            cxp = np.polyfit(u0, pts[:, 0], deg, w=wts)
            cyp = np.polyfit(u0, pts[:, 1], deg, w=wts)
            res_ = np.sqrt(np.mean((np.polyval(cxp, u0) - pts[:, 0]) ** 2 + (np.polyval(cyp, u0) - pts[:, 1]) ** 2))
            if res_ <= STROKE_FIT_RMS_TX:
                break
        r["centre_line_fit"] = {"degree": deg, "rms_texels": round(float(res_), 2)}
        uf = np.linspace(0, 1, max(400, int(Lp * 4)))
        sx, sy = np.polyval(cxp, uf), np.polyval(cyp, uf)
        seg = np.hypot(np.diff(sx), np.diff(sy))
        sarc = np.concatenate([[0.0], np.cumsum(seg)])
        Ltip = float(sarc[-1])
        sq = np.arange(0.0, Ltip, 0.5)
        cxs, cys = np.interp(sq, sarc, sx), np.interp(sq, sarc, sy)
        uq = np.interp(sq, sarc, uf)
        best = None
        hwp = np.maximum(hw_p, STROKE_MIN_HW_TX)
        for pw in np.linspace(0.4, 4.0, 37):
            Bm = np.stack([np.ones_like(u0), u0 ** pw], 1)
            coef, *_ = np.linalg.lstsq(Bm, hwp, rcond=None)
            a0, b0 = float(max(coef[0], STROKE_MIN_HW_TX)), float(max(coef[1], 0.0))
            err = float(np.mean((a0 + b0 * u0 ** pw - hwp) ** 2))
            if best is None or err < best[0]:
                best = (err, a0, b0, pw)
        _, a0, b0, pw = best
        a0 = min(a0, float(np.median(hwp[: max(3, len(hwp) // 10)])) + 0.3)
        hw = a0 + b0 * uq ** pw
        r["width_fit"] = {"tip_half_width_texels": round(a0, 2), "exit_half_width_texels": round(a0 + b0, 2), "power": round(pw, 2),
                          "rms_texels": round(float(np.sqrt(best[0])), 2)}
        tt = np.array([np.polyval(np.polyder(cxp), 0.0), np.polyval(np.polyder(cyp), 0.0)], float)
        tt /= max(np.linalg.norm(tt), 1e-9)
        Lpt = STROKE_TIP_POINT * float(hw[0])
        npt = int(Lpt / 0.5) if a_drawn is None else 0
        if npt > 0:
            ss_ = np.arange(npt, 0, -1) * 0.5
            cxs = np.concatenate([cxs[0] - ss_ * tt[0], cxs])
            cys = np.concatenate([cys[0] - ss_ * tt[1], cys])
            hw = np.concatenate([0.4 + (hw[0] - 0.4) * (1.0 - ss_ / Lpt), hw])
        t_ = np.array([np.polyval(np.polyder(cxp), 1.0), np.polyval(np.polyder(cyp), 1.0)], float)
        t_ /= max(np.linalg.norm(t_), 1e-9)
        p = np.array([cxs[-1], cys[-1]], float)
        ext, why = [], "length cap"
        if a_drawn is not None:
            hw[-1] = float(np.median(hw_p[-5:]))
        hwE = float(hw[-1])
        rr_ = int(np.ceil(hwE + 3.0))
        gs = []
        for k_ in range(1, 151, 5):
            q_ = p + k_ * t_
            ix_, iy_ = int(round(q_[0])), int(round(q_[1]))
            if 0 <= ix_ < w and 0 <= iy_ < h and gok[iy_, ix_]:
                gs.append(gdir[iy_, ix_])
        t0_ = t_.copy()
        dlt = 0.0
        if gs:
            g_ = np.mean(gs, 0)
            g_ /= max(np.linalg.norm(g_), 1e-9)
            dlt = float(np.arctan2(t0_[0] * g_[1] - t0_[1] * g_[0], t0_ @ g_))
        Lturn = max(abs(np.degrees(dlt)) / STROKE_TURN_DEG_PER_TX * 1.5, 1.0)
        r["root_turn_deg"] = round(float(np.degrees(dlt)), 1)
        for st_ in range(int(min(STROKE_EXT_MAX_TX, (STROKE_DRAWN_ROOT_MAX_X_TIP if a_drawn is not None else STROKE_ROOT_MAX_X_TIP) * Ltip) / 0.5)):
            uu_ = min(0.5 * (st_ + 1) / Lturn, 1.0)
            th_ = dlt * uu_ * uu_ * (3.0 - 2.0 * uu_)
            c_, s_ = np.cos(th_), np.sin(th_)
            t_ = np.array([c_ * t0_[0] - s_ * t0_[1], s_ * t0_[0] + c_ * t0_[1]])
            p = p + 0.5 * t_
            ix_, iy_ = int(round(p[0])), int(round(p[1]))
            if not (0 <= ix_ < w and 0 <= iy_ < h) or idx_map[iy_, ix_] < 0:
                why = "left the sheet"
                break
            ii = idx_map[iy_, ix_]
            if open_U[cyi[ii], cxi[ii]]:
                why = "reached the drawn opening"
                break
            if band_U is not None and st_ > 12 and not band_U[cyi[ii], cxi[ii]]:
                why = "left the band"
                break
            if Dh is not None and tz[ii] < Dh[cyi[ii], cxi[ii]] - STROKE_HEAD_BEHIND_MM / H_MM:
                why = "behind the head"
                break
            if alpha[max(iy_ - rr_, 0):iy_ + rr_ + 1, max(ix_ - rr_, 0):ix_ + rr_ + 1].max() > 0.1:
                why = "met another lash"
                break
            ext.append(p.copy())
        if ext:
            E_ = np.array(ext)
            cxs, cys = np.concatenate([cxs, E_[:, 0]]), np.concatenate([cys, E_[:, 1]])
            u_ = np.arange(1, len(E_) + 1) / float(len(E_))
            hw = np.concatenate([hw, hw[-1] * (1.0 - STROKE_ROOT_TAPER * u_ * u_ * (3.0 - 2.0 * u_))])
        P = np.stack([cxs, cys], 1)
        r.update({"tip_length_texels": round(Ltip, 1), "root_length_texels": round(0.5 * len(ext), 1), "root_stopped": why,
                  "exit_half_width_texels": round(hwE, 2), "root_end_half_width_texels": round(float(hw[-1]), 2),
                  "tip_half_width_texels": round(float(hw[0]), 2),
                  "colour": [round(v, 3) for v in inf["colour"]]})
        if a_drawn is not None:
            sub = alpha[y0:y1, x0:x1]
            a_d = a_drawn * near_sheet[y0:y1, x0:x1]
            better = a_d > sub
            rgb[y0:y1, x0:x1][better] = rgb_drawn[better]
            alpha[y0:y1, x0:x1] = np.maximum(sub, a_d)
            n_tip = len(cxs) - len(ext)
            k0 = max(n_tip - 16, 0)
            P = P[k0:]
            hw = np.concatenate([np.full(n_tip - k0, hwE), hw[n_tip:]])
            if len(ext) == 0:
                recs.append(r)
                continue
        m_ = float(hw.max()) + 3.0
        gx0, gx1 = max(int(np.floor(P[:, 0].min() - m_)), 0), min(int(np.ceil(P[:, 0].max() + m_)) + 1, w)
        gy0, gy1 = max(int(np.floor(P[:, 1].min() - m_)), 0), min(int(np.ceil(P[:, 1].max() + m_)) + 1, h)
        gy, gx = np.mgrid[gy0:gy1, gx0:gx1]
        d_, i_ = cKDTree(P).query(np.stack([gx.ravel(), gy.ravel()], 1).astype(np.float64))
        a_ = np.clip(hw[i_] - d_ + 0.5, 0.0, 1.0).reshape(gy.shape).astype(np.float32)
        a_ *= near_sheet[gy0:gy1, gx0:gx1]
        if solid_t is not None:
            a_ *= solid_t[gy0:gy1, gx0:gx1]
        sub = alpha[gy0:gy1, gx0:gx1]
        better = a_ > sub
        rgb[gy0:gy1, gx0:gx1][better] = np.asarray(inf["colour"], np.float32)
        alpha[gy0:gy1, gx0:gx1] = np.maximum(sub, a_)
        recs.append(r)
    inked = (alpha > 0.02) & hit
    ii = idx_map[inked]
    proj[cyi[ii], cxi[ii]] = True
    return alpha, rgb, proj, recs


def lash_alpha_clean(al, V, F, UV, w, h, join_mm=0.5, speck_mm2=0.25):
    """Clean the eyelash texture's alpha-0.5 contour: each lash piece is closed with a disk of radius join_mm
    and its holes are filled, specks under speck_mm2 are removed; only the side of 0.5 a texel lies on
    changes. Returns (alpha, record).
    """
    a3 = 0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1) * H_MM * H_MM
    t = UV[F] * np.array([w, h])
    a2 = 0.5 * np.abs((t[:, 1, 0] - t[:, 0, 0]) * (t[:, 2, 1] - t[:, 0, 1]) - (t[:, 2, 0] - t[:, 0, 0]) * (t[:, 1, 1] - t[:, 0, 1]))
    c = t.mean(1)
    cx_ = np.clip(c[:, 0].astype(int), 0, w - 1)
    cy_ = np.clip(c[:, 1].astype(int), 0, h - 1)
    ok = (a2 > 1e-6) & (a3 > 1e-12)
    ink_f = ok & (al[cy_, cx_] > 0.5)
    use = ink_f if ink_f.sum() >= 5 else ok
    k = float(np.median(np.sqrt(a3[use] / a2[use])))
    r = max(1, int(round(join_mm / k)))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    disk = (xx * xx + yy * yy) <= r * r
    M = al > 0.5
    lab, n = ndimage.label(ndimage.binary_dilation(M), structure=np.ones((3, 3)))
    M2 = M.copy()
    for i, sl in enumerate(ndimage.find_objects(lab), 1):
        if sl is None:
            continue
        y0, y1 = max(sl[0].start - r - 2, 0), min(sl[0].stop + r + 2, M.shape[0])
        x0, x1 = max(sl[1].start - r - 2, 0), min(sl[1].stop + r + 2, M.shape[1])
        sub = (lab[y0:y1, x0:x1] == i) & M[y0:y1, x0:x1]
        sub = np.pad(sub, r + 2)
        cl = ndimage.binary_fill_holes(ndimage.binary_closing(sub, structure=disk))[r + 2:-(r + 2), r + 2:-(r + 2)]
        M2[y0:y1, x0:x1] |= cl
    lab2, n2 = ndimage.label(M2, structure=np.ones((3, 3)))
    if n2:
        sizes = ndimage.sum(M2, lab2, range(1, n2 + 1)) * k * k
        M2 &= np.isin(lab2, 1 + np.nonzero(sizes >= speck_mm2)[0])
    out = np.where(M2 & ~M, 0.55, np.where(~M2 & M, 0.45, al))
    return out, {"mm_per_texel": round(k, 5), "closing_r_texels": r, "texels_added": int((M2 & ~M).sum()),
                 "texels_removed": int((~M2 & M).sum())}


def bake7(stem, m3_dir, layers, asm_z, out_dir, C, mk):
    """Bake the ink onto the two eye sheets' UVs (TEX, RGBA) by projection through the drawing's camera:
    each sheet takes its class mask from ink_classes; a texel takes ink only where it is its sheet's
    front-most surface and in front of the head. Writes eyeline.png, eyelash.png, layer_cover.npy,
    ink_classes.png, layers_bake.json.
    """
    import vroidfit_lines as vl
    from vroidfit_tex_util import pose_tensors, project_np, raster_uv
    pose = pose_tensors(json.loads((Path(m3_dir) / stem / "params.json").read_text()))
    H, W, U = C["H"], C["W"], vl.U
    C["stem"] = stem
    line_m, lash_m, crease_m, eye_m, crec = ink_classes(C, mk)
    a_all = C["ink_a"]
    d = Path(out_dir) / stem
    d.mkdir(parents=True, exist_ok=True)
    from vroidfit_render import subdivide_skin
    Vh, Fh, _, _ = subdivide_skin(asm_z["V"].astype(np.float64), asm_z["F"], asm_z["part"])
    xyh, Vch = project_np(Vh.astype(np.float32), pose)
    xyh = xyh.astype(np.float64)
    win = np.zeros(len(Fh), bool)
    for wn in ("eye_L", "eye_R"):
        x0, y0, x1, y1 = C["rec"]["windows"][wn]
        c = xyh[Fh].mean(1)
        win |= (c[:, 0] > x0 - 8) & (c[:, 0] < x1 + 8) & (c[:, 1] > y0 - 8) & (c[:, 1] < y1 + 8)
    Dh = _depth_U(xyh, Vch[:, 2].astype(np.float64), Fh[win], H, W, U)
    occ = OCC_MM / H_MM
    clear = HEAD_CLEAR_MM / H_MM
    rec = {"classes": crec}
    foot_any = np.zeros((H * U, W * U), bool)
    carried_full = np.zeros((H * U, W * U), bool)
    feet = {}
    carried = np.zeros((H * U, W * U), bool)
    openU = open_U(C, U)
    ring = np.zeros_like(openU)
    for wn in ("eye_L", "eye_R"):
        x0, y0, x1, y1 = C["rec"]["windows"][wn]
        sw = (slice(y0 * U, y1 * U), slice(x0 * U, x1 * U))
        ring[sw] = (ndimage.distance_transform_edt(~openU[sw]) <= EDGE_OPAQUE_PX * U) & ~openU[sw]
    inner = C["inner7"] if "inner7" in C else inner_strip(C, U)
    ring_ink = ring & line_m & (a_all > 0.05)
    opaque_zone = ring_ink | inner
    unmix_ref = None
    if UNMIX_RING:
        lum_ = C["img"] @ np.array([0.299, 0.587, 0.114], np.float32)
        white_ref = np.median(C["img"][openU & (lum_ > 0.80)], axis=0)
        ink_ref = np.median(C["img"][line_m & (a_all > 0.95)], axis=0)
        unmix_ref = (white_ref.astype(np.float64), ink_ref.astype(np.float64))
    ring_unmix = ring_ink
    if unmix_ref is not None and UNMIX_UPPER:
        ring_unmix = ring_ink & upper_side_U(C, U)
    if unmix_ref is not None and UNMIX_BAND and "band_cls" in C:
        ring_unmix = ring_ink & band_side_U(C, U)
    lash_cls, line_cls = lash_m, line_m | inner
    if STROKE_DRAWN:
        near_band = ndimage.binary_dilation(line_m, iterations=U)
        lash_cls, line_cls = lash_m & ~near_band, line_m | inner | (lash_m & near_band)
    for nm, cls in (("eyelash", lash_cls), ("eyeline", line_cls)):
        L = layers[nm]
        V_, F_, UV_ = L["V"], L["F"], L["UV"]
        xy, Vc = project_np(V_.astype(np.float32), pose)
        xy, zc = xy.astype(np.float64), Vc[:, 2].astype(np.float64)
        fn = np.cross(Vc[F_[:, 1]] - Vc[F_[:, 0]], Vc[F_[:, 2]] - Vc[F_[:, 0]])
        nz = fn[:, 2] / np.maximum(np.linalg.norm(fn, axis=1), 1e-12)
        Ds = _depth_U(xy, zc, F_, H, W, U)
        im = Image.new("L", (W * U, H * U), 0)
        dr = ImageDraw.Draw(im)
        P_ = (xy + 0.5) * U - 0.5
        for f in F_[np.abs(nz) > 0.05]:
            dr.polygon([tuple(P_[i]) for i in f], fill=255)
        foot = (np.asarray(im) > 0) & (Ds >= Dh + clear)
        w, h = TEX
        uvf = UV_[F_].copy()
        uvf[..., 1] = 1.0 - uvf[..., 1]
        uvs = uvf.copy()
        uvs[..., 1] = uvs[..., 1] * (h / w) + (1 - h / w)
        fid_sq, bary_sq = raster_uv(uvs, w)
        fid, bary = fid_sq[:h], bary_sq[:h]
        hit = fid >= 0
        Pt = (bary[hit][:, :, None] * V_[F_[fid[hit]]]).sum(1)
        txy, tV = project_np(Pt.astype(np.float32), pose)
        fx = (txy[:, 0] + 0.5) * U - 0.5
        fy = (txy[:, 1] + 0.5) * U - 0.5
        tz = tV[:, 2].astype(np.float64)
        cx = np.clip(np.round(fx).astype(int), 0, W * U - 1)
        cy = np.clip(np.round(fy).astype(int), 0, H * U - 1)
        front_self = tz >= Ds[cy, cx] - occ
        front_head = tz >= Dh[cy, cx] + clear
        am = (a_all * cls).astype(np.float32)
        a = ndimage.map_coordinates(am, [fy, fx], order=1, mode="constant")
        del am
        a_raw = a.copy()
        col = np.stack([ndimage.map_coordinates(C["ink_c"][..., c], [fy, fx], order=1, mode="nearest") for c in range(3)], 1)
        vis = front_self & front_head & (np.abs(nz[fid[hit]]) > 0.05)
        if INK7:
            if nm == "eyelash":
                vis = front_head & (np.abs(nz[fid[hit]]) > 0.05)
            else:
                vis = (tz >= Ds[cy, cx] - LINE_OCC7_MM / H_MM) & front_head & (np.abs(nz[fid[hit]]) > 0.05)
            LWt = np.array([0.299, 0.587, 0.114])
            for wn in ("eye_L", "eye_R"):
                x0, y0, x1, y1 = C["rec"]["windows"][wn]
                sw = (slice(y0 * U, y1 * U), slice(x0 * U, x1 * U))
                solid = cls[sw] & (a_all[sw] >= 0.6)
                if not solid.any():
                    continue
                _, (iy_, ix_) = ndimage.distance_transform_edt(~solid, return_indices=True)
                mw = (fx >= x0 * U) & (fx < x1 * U - 1) & (fy >= y0 * U) & (fy < y1 * U - 1)
                ry = np.clip(np.round(fy[mw]).astype(int) - y0 * U, 0, solid.shape[0] - 1)
                rx = np.clip(np.round(fx[mw]).astype(int) - x0 * U, 0, solid.shape[1] - 1)
                near_col = C["img"][sw][iy_[ry, rx], ix_[ry, rx]]
                light = (col[mw] @ LWt) > (near_col @ LWt) + 0.15
                cm = col[mw]
                cm[light] = near_col[light]
                col[mw] = cm
                del iy_, ix_
        if nm == "eyeline":
            oz = ndimage.map_coordinates(opaque_zone.astype(np.float32), [fy, fx], order=1, mode="constant") > 0.5
            a = np.where(oz, 1.0, a)
            if oz.any():
                col[oz] = np.stack([ndimage.map_coordinates(C["img"][..., c], [fy[oz], fx[oz]], order=1, mode="nearest") for c in range(3)], 1)
            if unmix_ref is not None:
                rz = oz & (ndimage.map_coordinates(ring_unmix.astype(np.float32), [fy, fx], order=1, mode="constant") > 0.5)
                rz &= ~(ndimage.map_coordinates(inner.astype(np.float32), [fy, fx], order=1, mode="constant") > 0.5)
                if rz.any():
                    wr, kr = unmix_ref
                    dd = wr - kr
                    al_ = np.clip(((wr[None, :] - col[rz]) @ dd) / max(float(dd @ dd), 1e-9), 0.0, 1.0)
                    col[rz] = kr.astype(np.float32)
                    a = a.astype(np.float32)
                    a[rz] = al_.astype(np.float32)
        a = np.where(vis, a, 0.0)
        rgba = np.zeros((h, w, 4), np.float32)
        ys, xs = np.nonzero(hit)
        rgba[ys, xs, :3] = col * 255.0
        rgba[ys, xs, 3] = np.clip(a, 0, 1) * 255.0
        st_cov = None
        if nm == "eyelash" and "stroke" in L:
            rgba = np.zeros((h, w, 4), np.float32)
            rgba[..., :3] = L["stroke"][1] * 255.0
            rgba[..., 3] = np.clip(L["stroke"][0], 0, 1) * 255.0
            if LASH_ALPHA_CLEAN:
                al_c, rec_lac = lash_alpha_clean(rgba[..., 3] / 255.0, V_, F_, UV_, w, h)
                rgba[..., 3] = al_c * 255.0
                rec.setdefault("lash_alpha_clean", rec_lac)
            fm_ = front_self & front_head & (np.abs(nz[fid[hit]]) > 0.05) & (L["stroke"][0][ys, xs] > (0.02 if STROKE_DRAWN else 0.5))
            st_cov = np.zeros((H * U, W * U), bool)
            st_cov[cy[fm_], cx[fm_]] = True
            st_cov = ndimage.binary_closing(st_cov, iterations=2)
            if STROKE_DRAWN:
                st_cov = ndimage.binary_dilation(st_cov, iterations=1)
        have = rgba[..., 3] > 8
        if have.any():
            _, (iy, ix) = ndimage.distance_transform_edt(~have, return_indices=True)
            rgba[..., :3] = np.where(have[..., None], rgba[..., :3], rgba[iy, ix, :3])
        dist, (jy, jx) = ndimage.distance_transform_edt(~hit, return_indices=True)
        padm = (dist > 0) & (dist <= 4)
        rgba[..., 3] = np.where(padm, rgba[jy, jx, 3], rgba[..., 3])
        Image.fromarray(np.clip(rgba, 0, 255).astype(np.uint8), "RGBA").save(d / f"{nm}.png")
        foot_any |= foot
        feet[nm] = foot
        if INK7 and nm == "eyeline":
            carried |= (cls & ndimage.binary_erosion(foot, iterations=U) & (a_all > 0.02)) | (opaque_zone & foot)
        elif st_cov is not None:
            carried |= cls & (foot if STROKE_DRAWN else ndimage.binary_erosion(foot, iterations=U)) & (a_all > 0.02) & st_cov
            if STROKE_DRAWN and LASH_SKIN_HALO_PX > 0:
                carried |= (ndimage.binary_dilation(st_cov, iterations=int(round(LASH_SKIN_HALO_PX * U))) & (a_all > 0.02)
                            & ~line_cls & ~crease_m)
        else:
            carried |= cls & (ndimage.binary_erosion(foot, iterations=U) | ((opaque_zone & foot) if nm == "eyeline" else False)) & (a_all > 0.02)
        carried_full |= cls & foot & (a_all > 0.02)
        ink_cls = cls & (a_all > 0.25)
        rec[nm] = {"texels": int(hit.sum()), "inked_texels": int((rgba[..., 3] > 25).sum()),
                   "class_ink_px_at_crop": round(float(ink_cls.sum()) / U / U, 1),
                   "class_ink_outside_footprint_px_at_crop": round(float((ink_cls & ~foot).sum()) / U / U, 1),
                   "texels_refused_behind_own_sheet": int((~front_self & (a_raw > 0.25)).sum()),
                   "texels_refused_behind_head": int((~front_head & (a_raw > 0.25)).sum())}
        if nm == "eyeline" and unmix_ref is not None:
            rec[nm]["ring_unmixed"] = {"eye_white_rgb": [round(float(v), 3) for v in unmix_ref[0]],
                                       "band_ink_rgb": [round(float(v), 3) for v in unmix_ref[1]]}
        if nm == "eyelash" and STROKE_DRAWN and LASH_SKIN_HALO_PX > 0:
            rec[nm]["skin_cleaned_round_the_lashes_crop_px"] = LASH_SKIN_HALO_PX
        del Ds, fid_sq, bary_sq, fid, bary, rgba, dist, jy, jx, a_raw
    openU = open_U(C, U)
    skin_clean = carried & ~(openU & ~inner)
    np.save(d / "layer_cover.npy", np.packbits(skin_clean))
    left = (a_all > 0.25) & ~(crease_m if CREASE_ON != "eyeline" else False) & ~carried_full & ~openU & eye_m
    rec["eye_ink_left_on_skin_px_at_crop"] = round(float(left.sum()) / U / U, 1)
    rec["crease_px_at_crop"] = round(float((crease_m & (a_all > 0.25)).sum()) / U / U, 1)
    rec["crease_on"] = CREASE_ON
    tiles = []
    for wn in ("eye_L", "eye_R"):
        x0, y0, x1, y1 = C["rec"]["windows"][wn]
        sl = (slice(y0 * U, y1 * U), slice(x0 * U, x1 * U))
        base = np.clip(C["img"][sl], 0, 1) * 0.35 + 0.65
        A = np.clip(a_all[sl], 0, 1)[..., None]
        colm = np.zeros(base.shape)
        colm[line_m[sl]] = (0.15, 0.40, 0.90)
        colm[lash_m[sl]] = (0.95, 0.50, 0.10)
        colm[line_m[sl] & lash_m[sl]] = (0.55, 0.15, 0.65)
        colm[crease_m[sl]] = (0.10, 0.65, 0.20)
        colm[left[sl]] = (0.90, 0.05, 0.05)
        tile = base * (1 - A) + colm * A
        for nm, ec in (("eyeline", (0.05, 0.15, 0.55)), ("eyelash", (0.65, 0.30, 0.0))):
            f_ = feet[nm][sl]
            tile[f_ ^ ndimage.binary_erosion(f_, iterations=2)] = ec
        tiles.append(tile)
    wmax = max(t.shape[1] for t in tiles)
    tiles = [np.pad(t, ((0, 8), (0, wmax - t.shape[1]), (0, 0)), constant_values=1.0) for t in tiles]
    Image.fromarray((np.concatenate(tiles, 0) * 255).astype(np.uint8)).save(d / "ink_classes.png")
    (d / "layers_bake.json").write_text(json.dumps(rec, indent=1))
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stems", nargs="*", default=["AN_A01"])
    ap.add_argument("--asm-dir", required=True)
    ap.add_argument("--m3-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-bake", action="store_true", help="geometry and offsets only, without the texture bake")
    ap.add_argument("--brow", action="store_true", help="also build the brow sheet and bake brow.png")
    ap.add_argument("--smooth-push", action="store_true", help="spread every push over the sheet's mesh (ring_max_mean)")
    ap.add_argument("--skin-bind", choices=("vertex", "rim"), default=None,
                    help="eye sheets follow the lid skin: eyeline bound per vertex (vertex) or by its rim root (rim); eyelash always by its root")
    ap.add_argument("--rim-fit", choices=("cubic", "pchip", "pchip_s"), default="cubic",
                    help="rim displacements: cubic = one cubic in the arc fraction, pchip = through every rim row, pchip_s = rows smoothed first")
    ap.add_argument("--ink7", action="store_true", help="ink rules: real lashes only on the eyelash sheet, solid roots, own-sheet depth tolerance, "
                                                        "ink-coloured edges, clean skin")
    ap.add_argument("--band-cover", action="store_true",
                    help="with the eye closed all the way, the upper band covers the lower lid's pieces of the eyeline sheet (vroidfit_bandcover.py)")
    ap.add_argument("--lash-stroke", action="store_true",
                    help="with --ink7: draw every real lash as one stroke on the eyelash sheet's own UV (lash_strokes_uv)")
    ap.add_argument("--lash-drawn", action="store_true",
                    help="implies --lash-stroke: each lash's drawn part is the drawing's own smoothed outline, made solid; its root is a stroke")
    ap.add_argument("--lash-skin-halo", type=float, default=0.0,
                    help="with --lash-drawn: also clean the skin within this many crop px of the lashes' front coverage")
    ap.add_argument("--rebuild-close", action="store_true",
                    help="rebuild the eyeline band's closed targets from the head's upper lid margin (vroidfit_closeline.py)")
    ap.add_argument("--shrink-tail", type=float, default=None,
                    help="K: closed all the way, the band's part past the outer eye corner is K times as long about its anchor at the corner")
    ap.add_argument("--lash-rigid", default=None, choices=("trans", "rot"),
                    help="with --shrink-tail: in its targets each lash moves as one piece with the band at its root (rot: plus the band's turn)")
    ap.add_argument("--lash-fan", default=None, choices=("target", "band"),
                    help="each lash group closes as one rigid motion: target = rigid fit of its closed target, band = follows the band at its roots")
    ap.add_argument("--lash-fan-clear-mm", type=float, default=0.3, help="clearance of --lash-fan-clear-all in mm")
    ap.add_argument("--lash-fan-clear-all", action="store_true",
                    help="with --lash-fan: each lash group is also kept --lash-fan-clear-mm off the whole head's skin, at half and full weight")
    ap.add_argument("--lash-fan-shift", default="",
                    help="with --lash-fan: N,U in mm, the outer fan's closed place moved toward the nose by N and up by U (mirrored per eye)")
    ap.add_argument("--lash-fan-attach", action="store_true",
                    help="with --lash-fan: each group's roots are put back onto the band points they touched at rest (a 2D rigid motion)")
    ap.add_argument("--lash-fan-inner", default="rigid", choices=("rigid", "similar"),
                    help="with --lash-fan target: fit the inner lash (a group of one) as a rigid motion or as a similarity")
    ap.add_argument("--lash-fan-band-s", default="",
                    help="with --lash-fan band: S0,S1, fit the band's motion on that stretch of the rim parameter s only, without the anchor")
    ap.add_argument("--lash-fan-root-w", type=float, default=10.0,
                    help="with --lash-fan target: weight of the vertices nearest each lash's root in the fit")
    ap.add_argument("--tail-lower", action="store_true",
                    help="with --shrink-tail: the lower strip's part past the outer corner (along the lower rim) takes the same similarity")
    ap.add_argument("--tail-rot-at", type=float, default=None,
                    help="with --shrink-tail: the similarity turns as the band's closed target turns the band at this rim parameter s")
    ap.add_argument("--tail-s0", type=float, default=None,
                    help="with --shrink-tail: the blend from the band's closed target to the shrunk tail starts at this rim parameter s")
    ap.add_argument("--tuck-lower", action="store_true",
                    help="when the eye closes, the lower strip tucks itself under the band (implies --band-cover's lower-first draw order)")
    ap.add_argument("--unmix-ring", action="store_true",
                    help="bake the band's lower-edge ring as the band's ink colour with an alpha measured against the eye white")
    ap.add_argument("--unmix-ring-upper", action="store_true",
                    help="--unmix-ring along the opening's upper arc only (not the lower lid line's edge)")
    ap.add_argument("--unmix-ring-band", action="store_true",
                    help="--unmix-ring only on the ring texels nearer the band's ink than the lower pieces' (needs --band-cover)")
    ap.add_argument("--unfold-sheet", nargs="?", const="push", default=None, choices=("push", "xy"),
                    help="unfold the eyeline sheet: no inked face turns over in the front view at any expression weight (xy: in-plane moves only)")
    ap.add_argument("--lash-follow-cover", action="store_true",
                    help="with --band-cover-smooth: the whole eyelash sheet takes the band's extra closed-eye move")
    ap.add_argument("--band-back", type=float, default=0.0,
                    help="the band may come back toward the lower ink it covers by at most this many mm")
    ap.add_argument("--band-cover-smooth", action="store_true",
                    help="implies --band-cover: the band's moves are smooth along the eye and bounded in the front and turned views")
    ap.add_argument("--lash-root-follow", default="", help="D0,D1 in mm: eyelash vertices within D0 of the eyeline sheet take its motion, fading to "
                                                           "VRoid's own by D1")
    ap.add_argument("--sym-sheets", default="", help="sheets made mirror images on a symmetrized head (its asm sym.json), e.g. eyelash")
    ap.add_argument("--ink-min-drop", type=float, default=None,
                    help="lower-lid and strand ink counts only within --ink-core-px of pixels this much darker (luminance) than the local skin")
    ap.add_argument("--ink-core-px", type=float, default=1.5, help="with --ink-min-drop: crop px of soft edge kept round the solid ink")
    ap.add_argument("--cover-iters", type=int, default=4, help="number of rounds of cover_stretch")
    ap.add_argument("--brow-smooth-px", type=float, default=None, help="Gaussian along each brow's top and bottom edge, in drawing px "
                                                                       "(BROW_SMOOTH_DRAW_PX)")
    ap.add_argument("--brow-tip-px", type=float, default=None, help="length over which each brow's ends taper to a point, in drawing px "
                                                                    "(BROW_TIP_DRAW_PX)")
    ap.add_argument("--inner-lash-to-line", type=float, default=None, help="real-lash cores within F x the opening's width (along x) of its inner "
                                                                           "corner go on the eyeline sheet")
    ap.add_argument("--crease-follow-band", type=float, default=None, help="eyeline vertices within R crop px of the crease's ink take the band's "
                                                                           "motion in every expression")
    ap.add_argument("--brow-eye-gap", type=float, default=None, help="the brow keeps this share of its rest gap to the eye's ink in every expression")
    ap.add_argument("--brow-mirror", default="", choices=("", "auto", "L", "R"), help="use one brow whole and mirror it onto the other side: auto, "
                                                                                      "L or R")
    ap.add_argument("--brow-drop-drawn", action="store_true", help="the brow darkness filter (--brow-min-drop-rel) tests the drawn darkness, alpha "
                                                                   "x drop")
    ap.add_argument("--brow-tip-shape", default="linear", choices=("linear", "parabolic"), help="taper of the brow ends: linear or parabolic")
    ap.add_argument("--crease-smooth-px", type=float, default=None, help="redraw the crease as a smooth stroke: Gaussian of this many crop px along "
                                                                         "the arc (smooth_crease)")
    ap.add_argument("--crease-open-px", type=float, default=None, help="apply the crease rule to the ink mask opened by a disk of this radius in "
                                                                       "crop px")
    ap.add_argument("--open-fine", action="store_true", help="rasterise the drawn openings at 4 x the crop from their polygons (open_U)")
    ap.add_argument("--sym-push-sheets", default="", help="sheets whose rest view push is mirrored (per mirror pair the larger need), e.g. eyeline")
    ap.add_argument("--edge-opaque-upper-px", type=float, default=None, help="the inner strip's reach (crop px) along the opening's upper arc")
    ap.add_argument("--edge-opaque-px", type=float, default=None, help="width in crop px of the eyeline sheet's opaque edge along the drawn "
                                                                       "openings (EDGE_OPAQUE_PX)")
    ap.add_argument("--low-whole", action="store_true", help="with --band-cover: far lower ink is judged per piece (by its nearest pixel), not per "
                                                             "pixel")
    ap.add_argument("--lash-alpha-clean", action="store_true", help="close the eyelash texture's alpha-0.5 contour per lash piece (lash_alpha_clean)")
    ap.add_argument("--brow-min-drop-rel", type=float, default=None, help="keep only brow pixels at least R x the brow's own darkness darker than "
                                                                          "the skin (brow_drop_filter)")
    ap.add_argument("--band-caps", default="", help="DOWN_PX,FWD_MM: caps of the smooth band cover's moves, down in crop px and forward in mm")
    ap.add_argument("--cover-inside-px", type=float, default=0.0, help="ink counts as covered only this many crop px inside the sheet's footprint")
    ap.add_argument("--sym-view-push", action="store_true",
                    help="a sheet in --sym-sheets takes, per mirror pair, the larger rest view push")
    ap.add_argument("--sym-cover-rounds", type=int, default=1, help="number of stretch + mirror rounds on a sheet in --sym-sheets")
    ap.add_argument("--view-push-cap", default="",
                    help="REST[,EXPR] in mm: cap of the view push at rest (and, if given, in the expressions)")
    args = ap.parse_args()
    global INK_MIN_DROP, INK_CORE_PX, COVER_ITERS, SYM_VIEW_PUSH, SYM_COVER_ROUNDS, VIEW_PUSH_REST_MM, VIEW_PUSH_MAX_MM, COVER_INSIDE_PX
    COVER_INSIDE_PX = float(args.cover_inside_px)
    INK_MIN_DROP, INK_CORE_PX = args.ink_min_drop, float(args.ink_core_px)
    COVER_ITERS, SYM_VIEW_PUSH, SYM_COVER_ROUNDS = int(args.cover_iters), args.sym_view_push, int(args.sym_cover_rounds)
    global BROW_MIN_DROP_REL, LASH_ALPHA_CLEAN
    LASH_ALPHA_CLEAN = args.lash_alpha_clean
    BROW_MIN_DROP_REL = args.brow_min_drop_rel
    global CREASE_SMOOTH_PX
    CREASE_SMOOTH_PX = args.crease_smooth_px
    global CREASE_OPEN_PX
    CREASE_OPEN_PX = args.crease_open_px
    global OPEN_FINE
    OPEN_FINE = bool(args.open_fine)
    global BROW_TIP_DRAW_PX, BROW_TIP_SHAPE
    if args.brow_tip_px is not None:
        BROW_TIP_DRAW_PX = float(args.brow_tip_px)
    BROW_TIP_SHAPE = args.brow_tip_shape
    global BROW_EYE_GAP, CREASE_FOLLOW_PX, INNER_LASH_TO_LINE
    INNER_LASH_TO_LINE = args.inner_lash_to_line
    CREASE_FOLLOW_PX = args.crease_follow_band
    BROW_EYE_GAP = args.brow_eye_gap
    global BROW_DROP_DRAWN
    BROW_DROP_DRAWN = bool(args.brow_drop_drawn)
    global BROW_SMOOTH_DRAW_PX
    if args.brow_smooth_px is not None:
        BROW_SMOOTH_DRAW_PX = float(args.brow_smooth_px)
    global SYM_PUSH_SHEETS
    SYM_PUSH_SHEETS = tuple(x for x in args.sym_push_sheets.split(",") if x)
    global EDGE_OPAQUE_UPPER_PX
    EDGE_OPAQUE_UPPER_PX = args.edge_opaque_upper_px
    global EDGE_OPAQUE_PX
    if args.edge_opaque_px is not None:
        EDGE_OPAQUE_PX = float(args.edge_opaque_px)
    global LOW_WHOLE
    LOW_WHOLE = args.low_whole
    if args.view_push_cap:
        vv_ = [float(x) for x in args.view_push_cap.split(",")]
        VIEW_PUSH_REST_MM = vv_[0]
        if len(vv_) > 1:
            VIEW_PUSH_MAX_MM = vv_[1]
    global SMOOTH_PUSH, SKIN_BIND, RIM_FIT, SYM_SHEETS, LASH_ROOT_FOLLOW, INK7, LASH_STROKE, BAND_COVER, STROKE_DRAWN, BAND_COVER_SMOOTH, LASH_FOLLOW_COVER, UNFOLD_SHEET, LASH_SKIN_HALO_PX, UNMIX_RING, TUCK_LOWER, REBUILD_CLOSE, SHRINK_TAIL, LASH_RIGID, TAIL_LOWER, TAIL_ROT_AT, TAIL_S0, LASH_FAN
    SHRINK_TAIL = args.shrink_tail
    LASH_FAN = args.lash_fan
    global LASH_FAN_ROOT_W, LASH_FAN_BAND_S, LASH_FAN_ATTACH, LASH_FAN_INNER
    LASH_FAN_ATTACH, LASH_FAN_INNER = args.lash_fan_attach, args.lash_fan_inner
    global LASH_FAN_SHIFT, LASH_FAN_CLEAR_ALL
    LASH_FAN_CLEAR_ALL = args.lash_fan_clear_all
    global LASH_FAN_CLEAR_MM
    LASH_FAN_CLEAR_MM = float(args.lash_fan_clear_mm)
    LASH_FAN_SHIFT = tuple(float(x) for x in args.lash_fan_shift.split(",")) if args.lash_fan_shift else None
    LASH_FAN_ROOT_W = float(args.lash_fan_root_w)
    LASH_FAN_BAND_S = tuple(float(x) for x in args.lash_fan_band_s.split(",")) if args.lash_fan_band_s else None
    LASH_RIGID, TAIL_LOWER, TAIL_ROT_AT, TAIL_S0 = args.lash_rigid, args.tail_lower, args.tail_rot_at, args.tail_s0
    INK7 = args.ink7
    STROKE_DRAWN = args.lash_drawn
    LASH_STROKE = args.lash_stroke or STROKE_DRAWN
    BAND_COVER_SMOOTH = args.band_cover_smooth
    BAND_COVER = args.band_cover or BAND_COVER_SMOOTH
    LASH_FOLLOW_COVER = args.lash_follow_cover
    UNFOLD_SHEET = args.unfold_sheet
    LASH_SKIN_HALO_PX = float(args.lash_skin_halo)
    UNMIX_RING = args.unmix_ring
    global UNMIX_UPPER
    UNMIX_UPPER = args.unmix_ring_upper
    if UNMIX_UPPER:
        UNMIX_RING = True
    global UNMIX_BAND
    UNMIX_BAND = args.unmix_ring_band
    if UNMIX_BAND:
        UNMIX_RING = True
    TUCK_LOWER = args.tuck_lower
    REBUILD_CLOSE = args.rebuild_close
    if TUCK_LOWER:
        BAND_COVER = True
    if args.band_caps:
        import vroidfit_bandcover as vbc
        vbc.SMOOTH_CAP_PX, vbc.SMOOTH_FWD_CAP_MM = (float(x) for x in args.band_caps.split(","))
    if args.band_back > 0:
        import vroidfit_bandcover as vbc
        vbc.SMOOTH_BACK_MM = float(args.band_back)
    LASH_ROOT_FOLLOW = tuple(float(x) for x in args.lash_root_follow.split(",")) if args.lash_root_follow else None
    SMOOTH_PUSH = args.smooth_push
    SKIN_BIND = args.skin_bind
    RIM_FIT = args.rim_fit
    SYM_SHEETS = tuple(x for x in args.sym_sheets.split(",") if x)
    vro = L6.load_vroid()
    ref = vroid_reference(vro)
    for s in args.stems:
        stem = vc.stem_of(s)
        import vroidfit_lines as vl
        from vroidfit_tex_util import pose_tensors
        C = vl.clean_drawing(stem, need=("img", "ink_a", "ink_c") + (("skin",) if INK_MIN_DROP is not None else ()))
        C["stem"] = stem
        mk = vc.load_marks(stem, frame="crop")
        line_m, lash_m, crease_m_, _, _ = ink_classes(C, mk)
        pose = pose_tensors(json.loads((Path(args.m3_dir) / stem / "params.json").read_text()))
        z0 = np.load(Path(args.asm_dir) / stem / "asm.npz", allow_pickle=True)
        skin_open = skin_in_opening(z0, pose, C, vl.U)
        inner = inner_strip(C, vl.U, skin_open=skin_open)
        C["inner7"] = inner
        del z0, skin_open
        tg = {"eyeline": (line_m & (C["ink_a"] > 0.25)) | inner, "eyelash": lash_m & (C["ink_a"] > 0.25)}
        if STROKE_DRAWN:
            tg["eyeline"] = tg["eyeline"] | (lash_m & ndimage.binary_dilation(line_m, iterations=vl.U) & (C["ink_a"] > 0.25))
        tg["eyeline_inner"] = inner
        if CREASE_FOLLOW_PX is not None:
            tg["crease_m"] = crease_m_
        for nm in VIEW_PUSH + (("eyelash",) if INK7 else ()):
            src_m = (line_m if nm == "eyeline" else lash_m) & (C["ink_a"] > 0.02)
            if nm == "eyeline":
                src_m = src_m | inner
            tg[nm + "_push_ink"] = ndimage.binary_dilation(src_m, iterations=int(round(VIEW_INK_GROW_PX * vl.U)))
        if LASH_STROKE and "lash_tip_lab" in C:
            tg["lash_tip_lab"], tg["lash_info"], tg["ink_a"] = C["lash_tip_lab"], C["lash_info"], C["ink_a"]
            if STROKE_DRAWN:
                tg["ink_c"] = C["ink_c"]
            tg["open_U"] = open_U(C, vl.U)
            tg["band_U"] = ndimage.binary_dilation(line_m, iterations=vl.U)
        if BAND_COVER and "band_cls" in C:
            tg["band_cls"], tg["low_cls"] = C["band_cls"], C["low_cls"]
            if "open_U" not in tg:
                tg["open_U"] = open_U(C, vl.U)
            tg["mid_x"] = 0.5 * (float(np.mean(np.asarray(mk["opening"][-1], float)[:, 0])) +
                                 float(np.mean(np.asarray(mk["opening"][1], float)[:, 0])))
        del line_m, lash_m, inner
        bsrc, brow_recs = None, {}
        if args.brow:
            import vroidfit_brows as vbr
            vbr.MIRROR_FROM = args.brow_mirror or None
            bsrc = vbr.brow_source(stem)
            brow_recs["brow_source"] = bsrc["rec"]
            r0, c0 = bsrc["off"]
            hh, ww = bsrc["a"].shape
            H4, W4 = C["img"].shape[:2]
            rr, cc = min(hh, H4 - r0), min(ww, W4 - c0)
            bald = np.zeros((hh, ww, 3), np.float32)
            bald[:rr, :cc] = C["img"][r0:r0 + rr, c0:c0 + cc]
            _, s_px = vc.m0_map(stem)
            if BROW_MIN_DROP_REL is not None:
                bsrc, brow_recs["brow_min_drop"] = brow_drop_filter(bsrc, bald, vl.U, BROW_MIN_DROP_REL)
            bsrc, brow_recs["brow_smoothing"] = smooth_brow(bsrc, vl.U, bald=bald, px_crop=float(s_px))
            tgb = np.zeros((H4, W4), bool)
            tgb[r0:r0 + rr, c0:c0 + cc] = bsrc["a"][:rr, :cc] > 0.25
            tg["brow"] = tgb
            del bald
        layers, rec, z, Fs = build7(stem, args.asm_dir, vro, with_brow=args.brow, stretch=(tg, pose, C["H"], C["W"], vl.U))
        del tg
        rec["vs_vroid_cage"] = versus_vroid(layers, z, ref)
        st = {}
        for nm in ("eyeline", "eyelash"):
            L = layers[nm]
            st[nm] = {}
            for n in ("blink", "joy", "a"):
                s1, s2, _ = stretch_p90(L["V"], L["F"], L["offs"][n])
                st[nm][n] = {"s1_p90": round(float(np.percentile(s1, 90)), 2), "s1_max": round(float(s1.max()), 2),
                             "s2_p10": round(float(np.percentile(s2, 10)), 2)}
        rec["stretch_all_triangles"] = st
        L6.save(stem, args.out, layers, rec)
        if not args.no_bake:
            if args.brow:
                rec.update(brow_recs)
                rec["brow_bake"] = L6.bake(stem, args.m3_dir, {"brow": layers["brow"]}, args.out, C=C, brow_src=bsrc)["brow"]
            rec["bake"] = bake7(stem, args.m3_dir, layers, z, args.out, C, mk)
            (Path(args.out) / stem / "layers.json").write_text(json.dumps(rec, indent=1))
        print(stem, json.dumps({k: rec[k] for k in ("vs_vroid_cage", "stretch_all_triangles")}), flush=True)
        if "bake" in rec:
            print(stem, "bake", json.dumps(rec["bake"]), flush=True)


if __name__ == "__main__":
    main()
