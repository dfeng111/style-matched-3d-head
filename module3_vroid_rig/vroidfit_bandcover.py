"""Band cover: in the closed-eye morph targets (blink, joy, blink_l, blink_r) the upper band of the eyeline sheet
covers the sheet's lower-lid pieces (the lower eyeline, the lower lashes' strokes) from the front.

The sheet's drawn ink is traced onto its upper and lower strips at rest, carried to each closed target and
projected through the drawing's camera; the band moves down and toward the camera, or the lower strip moves up
under it, until the band covers the lower ink, and the moves are added to the targets' offsets. Helpers unfold
faces that turn over in a target and order the lower strips' triangles before the upper strips'.
"""
import numpy as np
from scipy import ndimage
import sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / _d) for _d in ("module1_perception", "module2_vroid_fitter", "module3_vroid_rig", "module4_skin_bake", "evaluation") if str(Path(__file__).resolve().parents[1] / _d) not in sys.path]

MARGIN_PX = 2.5
RUN_PX = 5
CAP_PX = 10.0
DEPTH_MARGIN_MM = 0.50
FWD_CAP_MM = 2.5
LOW_REACH_PX = 6.0
CLOSED = {"blink": ("L", "R"), "joy": ("L", "R"), "blink_l": None, "blink_r": None}
H_MM = 243.2


def _trace(Vl, F, pose, mask, H, W, U, depth_U):
    """Map ink pixels (mask at U x the crop's resolution) to (triangle, barycentric) on the
    sheet's front-most triangle at rest.
    """
    from vroidfit_tex_util import project_np
    xy, Vc = project_np(Vl.astype(np.float32), pose)
    xy = xy.astype(np.float64)
    _, I = depth_U(xy, Vc[:, 2].astype(np.float64), F, H, W, U, fid_out=True)
    ys, xs = np.nonzero(mask & (I >= 0))
    tri = I[ys, xs]
    px = (xs + 0.5) / U - 0.5
    py = (ys + 0.5) / U - 0.5
    A, B, C_ = xy[F[tri, 0]], xy[F[tri, 1]], xy[F[tri, 2]]
    v0, v1 = B - A, C_ - A
    v2 = np.stack([px, py], 1) - A
    d00 = (v0 * v0).sum(1); d01 = (v0 * v1).sum(1); d11 = (v1 * v1).sum(1)
    d20 = (v2 * v0).sum(1); d21 = (v2 * v1).sum(1)
    den = d00 * d11 - d01 * d01
    den = np.where(np.abs(den) < 1e-12, 1e-12, den)
    b1 = (d11 * d20 - d01 * d21) / den
    b2 = (d00 * d21 - d01 * d20) / den
    return tri, np.clip(np.stack([1.0 - b1 - b2, b1, b2], 1), -0.05, 1.05)


def _project(P, pose):
    from vroidfit_tex_util import project_np
    xy, Vc = project_np(P.astype(np.float32), pose)
    return xy.astype(np.float64), Vc[:, 2].astype(np.float64)


def mesh_pieces(F, nv):
    """Connected pieces of a triangle mesh (shared vertices): a label per vertex."""
    parent = np.arange(nv)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for f in F:
        a, b, c = find(f[0]), find(f[1]), find(f[2])
        parent[b] = a
        parent[find(c)] = a
    lab = np.array([find(i) for i in range(nv)])
    _, lab = np.unique(lab, return_inverse=True)
    return lab


def strips(Vl, F, pose, mid_x):
    """The eyeline sheet's mesh pieces per eye: the LOWER strip (the lower lid line; the piece lowest in the
    image) and the UPPER strip (the band; the rest). -> per-vertex 'upper' / 'lower' and eye 'L' / 'R'
    """
    lab = mesh_pieces(F, len(Vl))
    xy, _ = _project(Vl, pose)
    eye = np.where(xy[:, 0] < mid_x, "L", "R")
    kind = np.full(len(Vl), "upper", dtype=object)
    for e in ("L", "R"):
        ids = np.unique(lab[eye == e])
        if len(ids) < 2:
            continue
        my = {k: float(xy[lab == k, 1].mean()) for k in ids}
        low_k = max(my, key=my.get)
        kind[lab == low_k] = "lower"
    return kind, eye


def lower_pieces(Vl, F, pose, H, W, U, ink_m, mid_x, depth_U):
    """The eyeline's drawn ink traced onto the sheet at rest -> (cover triangles, barycentrics: the
    ink on the upper strips; lower triangles, barycentrics: the ink on the lower strips;
    per-vertex strip kind and eye; record)
    """
    kind, eye = strips(Vl, F, pose, mid_x)
    t, b = _trace(Vl, F, pose, ink_m, H, W, U, depth_U)
    low_t = kind[F[t, 0]] == "lower"
    rec = {"ink_samples": int(len(t)), "on_the_lower_strips": int(low_t.sum()),
           "lower_strip_vertices": int((kind == "lower").sum()), "upper_strip_vertices": int((kind == "upper").sum())}
    return t[~low_t], b[~low_t], t[low_t], b[low_t], kind, eye, rec


def band_cover_offsets(Vl, F, offs, pose, H, W, U, ink_m, mid_x, depth_U):
    """Move the upper strip in the closed targets of offs {target: (n, 3)} (in place) so that it covers
    the lower strip's ink: per image column down by what is missing plus MARGIN_PX, then toward the
    camera to DEPTH_MARGIN_MM in front of the lower ink it covers. Vl (n, 3): the eyeline sheet at
    rest in head heights. -> a record
    """
    from scipy.spatial import cKDTree
    R, s_px = np.asarray(pose["R"], float), float(pose["s"])
    tb, bb, tl, bl, kind, eye_v, rec = lower_pieces(Vl, F, pose, H, W, U, ink_m, mid_x, depth_U)
    if len(tl) == 0 or len(tb) == 0:
        rec["skipped"] = "no ink on the lower or on the upper strips"
        return rec
    up_v = kind == "upper"
    xy0, _ = _project(Vl, pose)
    down3 = R.T @ np.array([0.0, -1.0, 0.0]) / s_px
    fwd3 = R.T @ np.array([0.0, 0.0, 1.0])
    rec["targets"] = {}
    eb = eye_v[F[tb, 0]]
    el = eye_v[F[tl, 0]]
    for n, eyes in CLOSED.items():
        if n not in offs:
            continue
        P = Vl + offs[n]
        if eyes is None:
            mv = {e: float(np.abs(offs[n][eye_v == e]).max()) if (eye_v == e).any() else 0.0 for e in ("L", "R")}
            eyes = (max(mv, key=mv.get),)
        xb, zb = _project((bb[:, :, None] * P[F[tb]]).sum(1), pose)
        xl, zl = _project((bl[:, :, None] * P[F[tl]]).sum(1), pose)
        add = np.zeros_like(Vl)
        trec = {}
        for e in eyes:
            mb, ml = eb == e, el == e
            if not mb.any() or not ml.any():
                continue
            edges = np.arange(np.floor(min(xb[mb, 0].min(), xl[ml, 0].min())) - 2, np.ceil(max(xb[mb, 0].max(), xl[ml, 0].max())) + 3)
            nb_ = len(edges) - 1
            ib = np.clip(np.digitize(xb[mb, 0], edges) - 1, 0, nb_ - 1)
            il = np.clip(np.digitize(xl[ml, 0], edges) - 1, 0, nb_ - 1)
            band_low = np.full(nb_, -np.inf)
            np.maximum.at(band_low, ib, xb[mb, 1])
            low_low = np.full(nb_, -np.inf)
            np.maximum.at(low_low, il, xl[ml, 1])
            have = np.isfinite(band_low) & np.isfinite(low_low)
            need = np.clip(np.where(have, low_low - band_low + MARGIN_PX, 0.0), 0.0, CAP_PX)
            need = np.array([need[max(0, i - RUN_PX):i + RUN_PX + 1].max() for i in range(nb_)])
            k = np.exp(-0.5 * (np.arange(-RUN_PX, RUN_PX + 1) / (RUN_PX / 2.0)) ** 2)
            need = np.maximum(np.convolve(need, k / k.sum(), mode="same"), 0.85 * need)
            cen = 0.5 * (edges[:-1] + edges[1:])
            sel_v = (eye_v == e) & up_v
            xv, _ = _project(P[sel_v], pose)
            dn = np.interp(xv[:, 0], cen, need)
            add[sel_v] += dn[:, None] * down3[None, :]
            Pm = P + add
            xb2, zb2 = _project((bb[mb][:, :, None] * Pm[F[tb[mb]]]).sum(1), pose)
            d_, j_ = cKDTree(xb2).query(xl[ml], k=1)
            cov = d_ <= 0.7
            gap = (zb2[j_] - zl[ml]) * H_MM
            fz = float(np.clip(np.max(DEPTH_MARGIN_MM - gap[cov]), 0.0, FWD_CAP_MM)) if cov.any() else 0.0
            add[sel_v] += (fz / H_MM) * fwd3[None, :]
            trec[e] = {"down_crop_px_p50_max": [round(float(np.median(dn)), 2), round(float(dn.max()), 2)],
                       "forward_mm": round(fz, 3),
                       "lower_ink_under_upper_ink_share": round(float(cov.mean()), 3),
                       "uncovered_crop_px2_estimate": round(float((~cov).sum()) / U / U, 1),
                       "upper_in_front_mm_min_p10_p50": [round(float(v), 3) for v in
                                                         [np.min(gap[cov] + fz)] + list(np.percentile(gap[cov] + fz, (10, 50)))] if cov.any() else None}
        offs[n] = offs[n] + add
        rec["targets"][n] = trec
    return rec


SMOOTH_MARGIN_PX = 2.0
SMOOTH_TOP_MARGIN_PX = 1.5
SMOOTH_SLOPE = 0.15
SMOOTH_CURV = 4.0
SMOOTH_DEPTH_MM = 0.30
SMOOTH_FWD_SLOPE_MM = 0.20
SMOOTH_CAP_PX = 14.0
SMOOTH_FWD_CAP_MM = 3.0
SMOOTH_BACK_MM = 0.0

def _smooth_move(xg, xc, lo, hi=None, slope=None, cap=None, xh=None, floor=0.0, w_lin=None, mu_abs=0.0):
    """The move along the eye as a piecewise-linear function on the grid xg: the least move that is >= lo at xc
    and <= hi at xh (both soft, at a high price), changes by at most slope per grid step, has little curvature
    and stays within floor .. cap. A linear programme. -> move on the grid, its slack below lo, above hi
    """
    from scipy.optimize import linprog
    from scipy import sparse
    slope = SMOOTH_SLOPE if slope is None else slope
    cap = SMOOTH_CAP_PX if cap is None else cap
    xh = xc if xh is None else xh
    lo = np.asarray(lo, float)
    hi = None if hi is None else np.asarray(hi, float)
    ng, nc = len(xg), len(xc)
    nh = 0 if hi is None else len(xh)
    if (nc == 0 or lo.max() <= 0) and (nh == 0 or hi.min() >= 0):
        return np.zeros(ng), np.zeros(nc), np.zeros(nh)

    def interp_rows(xq):
        j = np.clip(np.searchsorted(xg, xq) - 1, 0, ng - 2)
        t = np.clip((xq - xg[j]) / np.maximum(xg[j + 1] - xg[j], 1e-9), 0.0, 1.0)
        m = len(xq)
        return sparse.csr_matrix((np.r_[1.0 - t, t], (np.r_[np.arange(m), np.arange(m)], np.r_[j, j + 1])), shape=(m, ng))
    A = interp_rows(np.asarray(xc, float))
    Z = lambda r, c: sparse.csr_matrix((r, c))
    D1 = sparse.diags([-np.ones(ng - 1), np.ones(ng - 1)], [0, 1], shape=(ng - 1, ng), format="csr")
    D2 = sparse.diags([np.ones(ng - 2), -2.0 * np.ones(ng - 2), np.ones(ng - 2)], [0, 1, 2], shape=(ng - 2, ng), format="csr")
    na = ng - 2
    Ig = sparse.identity(ng, format="csr")
    blocks = [[-A, -sparse.identity(nc), Z(nc, nh), Z(nc, na), Z(nc, ng)]]
    b = [-lo]
    if nh:
        Ah = interp_rows(np.asarray(xh, float))
        blocks.append([Ah, Z(nh, nc), -sparse.identity(nh), Z(nh, na), Z(nh, ng)])
        b.append(hi)
    blocks += [[D1, Z(ng - 1, nc), Z(ng - 1, nh), Z(ng - 1, na), Z(ng - 1, ng)],
               [-D1, Z(ng - 1, nc), Z(ng - 1, nh), Z(ng - 1, na), Z(ng - 1, ng)],
               [D2, Z(na, nc), Z(na, nh), -sparse.identity(na), Z(na, ng)],
               [-D2, Z(na, nc), Z(na, nh), -sparse.identity(na), Z(na, ng)],
               [Ig, Z(ng, nc), Z(ng, nh), Z(ng, na), -Ig], [-Ig, Z(ng, nc), Z(ng, nh), Z(ng, na), -Ig]]
    b += [np.full(ng - 1, slope), np.full(ng - 1, slope), np.zeros(na), np.zeros(na), np.zeros(ng), np.zeros(ng)]
    wl = np.full(ng, 1.0 / ng) if w_lin is None else np.asarray(w_lin, float)
    c = np.r_[wl, np.full(nc, 1000.0), np.full(nh, 1000.0), np.full(na, SMOOTH_CURV), np.full(ng, mu_abs)]
    bounds = [(floor, cap)] * ng + [(0.0, None)] * (nc + nh + na + ng)
    r = linprog(c, A_ub=sparse.vstack([sparse.hstack(bl) for bl in blocks]).tocsr(), b_ub=np.concatenate(b), bounds=bounds, method="highs")
    if not r.success:
        return np.full(ng, float(np.clip(lo.max() if nc else 0.0, max(floor, 0.0), cap))), np.zeros(nc), np.zeros(nh)
    x = r.x
    return x[:ng], x[ng:ng + nc], x[ng + nc:ng + nc + nh]


SMOOTH_YAWS = (0.0, 30.0, -30.0, 45.0, -45.0, 60.0, -60.0)


def _group_pick(idx, val):
    """Per group (idx) the member with the largest val -> group ids, member indices."""
    o = np.lexsort((val, idx))
    gi = idx[o]
    last = np.r_[gi[1:] != gi[:-1], True]
    return gi[last], o[last]


def _view_bounds(xb, yb, ub_z, xl, yl, ul_z, xfb, yaws, m_bot, m_top, xfl=None):
    """The move down's bounds from views turned about the camera's vertical axis (a view's column is
    cos(yaw) x + sin(yaw) z): per view and column the band's lowest sample must end m_bot below the
    lowest lower sample, its highest m_top above the highest lower one. -> (front x, lower bound),
    (front x, upper bound) over all views
    """
    XL, LO, XH, HI = [], [], [], []
    for yaw in yaws:
        c, s_ = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
        ub, ul = c * xb + s_ * ub_z, c * xl + s_ * ul_z
        e0 = np.floor(min(ub.min(), ul.min())) - 1.0
        ib, il = np.floor(ub - e0).astype(int), np.floor(ul - e0).astype(int)
        gb, jb = _group_pick(ib, yb)
        gl, jl = _group_pick(il, yl)
        gbt, jbt = _group_pick(ib, -yb)
        glt, jlt = _group_pick(il, -yl)
        com, ia, ic = np.intersect1d(gb, gl, return_indices=True)
        XL.append(xfb[jb[ia]] if xfl is None else xfl[jl[ic]]); LO.append(yl[jl[ic]] - yb[jb[ia]] + m_bot)
        com, ia, ic = np.intersect1d(gbt, glt, return_indices=True)
        XH.append(xfb[jbt[ia]] if xfl is None else xfl[jlt[ic]]); HI.append(yl[jlt[ic]] - yb[jbt[ia]] - m_top)
    return np.concatenate(XL), np.concatenate(LO), np.concatenate(XH), np.concatenate(HI)


def band_cover_offsets_smooth(Vl, F, offs, pose, H, W, U, ink_m, mid_x, depth_U):
    """The band cover with smooth moves (_smooth_move), added to offs in place per closed target and eye:
    down by the least amount that takes the band below the lower ink and keeps its top above it in
    every column of the views turned by SMOOTH_YAWS, then forward to SMOOTH_DEPTH_MM in front of the
    lower ink it covers. -> a record
    """
    from scipy.spatial import cKDTree
    R, s_px = np.asarray(pose["R"], float), float(pose["s"])
    tb, bb, tl, bl, kind, eye_v, rec = lower_pieces(Vl, F, pose, H, W, U, ink_m, mid_x, depth_U)
    rec["mode"] = ("smooth: margins %.1f below / %.1f above (crop px) in the views %s, slope <= %.2f, depth %.2f mm, forward slope <= %.2f mm/px"
                   % (SMOOTH_MARGIN_PX, SMOOTH_TOP_MARGIN_PX, list(SMOOTH_YAWS), SMOOTH_SLOPE, SMOOTH_DEPTH_MM, SMOOTH_FWD_SLOPE_MM))
    if len(tl) == 0 or len(tb) == 0:
        rec["skipped"] = "no ink on the lower or on the upper strips"
        return rec
    up_v = kind == "upper"
    down3 = R.T @ np.array([0.0, -1.0, 0.0]) / s_px
    fwd3 = R.T @ np.array([0.0, 0.0, 1.0])
    rec["targets"] = {}
    eb = eye_v[F[tb, 0]]
    el = eye_v[F[tl, 0]]
    for n, eyes in CLOSED.items():
        if n not in offs:
            continue
        P = Vl + offs[n]
        if eyes is None:
            mv = {e: float(np.abs(offs[n][eye_v == e]).max()) if (eye_v == e).any() else 0.0 for e in ("L", "R")}
            eyes = (max(mv, key=mv.get),)
        xb, zb = _project((bb[:, :, None] * P[F[tb]]).sum(1), pose)
        xl, zl = _project((bl[:, :, None] * P[F[tl]]).sum(1), pose)
        add = np.zeros_like(Vl)
        trec = {}
        for e in eyes:
            mb, ml = eb == e, el == e
            if not mb.any() or not ml.any():
                continue
            sel_v = (eye_v == e) & up_v
            xv, _ = _project(P[sel_v], pose)
            xg = np.arange(np.floor(float(xv[:, 0].min())) - 1.0, np.ceil(float(xv[:, 0].max())) + 2.0, 1.0)
            fz_g = np.zeros(len(xg))
            dg = np.zeros(len(xg))
            for it in range(3):
                zb_px = (zb[mb] + np.interp(xb[mb, 0], xg, fz_g) / H_MM) * s_px
                yaws = (0.0,) if it == 0 else SMOOTH_YAWS
                XL, LO, XH, HI = _view_bounds(xb[mb, 0], xb[mb, 1], zb_px, xl[ml, 0], xl[ml, 1], zl[ml] * s_px, xb[mb, 0], yaws,
                                              SMOOTH_MARGIN_PX, SMOOTH_TOP_MARGIN_PX)
                dg, s_lo, s_hi = _smooth_move(xg, XL, LO, HI, xh=XH)
                yb2 = xb[mb, 1] + np.interp(xb[mb, 0], xg, dg)
                d_, j_ = cKDTree(np.stack([xb[mb, 0], yb2], 1)).query(xl[ml], k=1)
                cov = d_ <= 0.7
                gap = (zb[mb][j_] - zl[ml]) * H_MM
                if cov.any():
                    e0 = np.floor(xl[ml][cov, 0].min())
                    ic = np.floor(xl[ml][cov, 0] - e0).astype(int)
                    gk, jk = _group_pick(ic, SMOOTH_DEPTH_MM - gap[cov])
                    if SMOOTH_BACK_MM > 0:
                        xs_ = xl[ml][cov, 0][jk]
                        w_in = np.where((xg >= xs_.min()) & (xg <= xs_.max()), 1.0, 0.0)
                        fz_g, _, _ = _smooth_move(xg, xs_, (SMOOTH_DEPTH_MM - gap[cov])[jk], None, slope=SMOOTH_FWD_SLOPE_MM,
                                                  cap=SMOOTH_FWD_CAP_MM, floor=-SMOOTH_BACK_MM, w_lin=w_in, mu_abs=0.5)
                    else:
                        fz_g, _, _ = _smooth_move(xg, xl[ml][cov, 0][jk], (SMOOTH_DEPTH_MM - gap[cov])[jk], None,
                                                  slope=SMOOTH_FWD_SLOPE_MM, cap=SMOOTH_FWD_CAP_MM)
            dn = np.interp(xv[:, 0], xg, dg)
            fz = np.interp(xv[:, 0], xg, fz_g)
            add[sel_v] += dn[:, None] * down3[None, :] + (fz / H_MM)[:, None] * fwd3[None, :]
            gap_after = gap[cov] + np.interp(xl[ml][cov, 0], xg, fz_g) if cov.any() else np.zeros(0)
            trec[e] = {"down_crop_px_min_p50_max": [round(float(v), 2) for v in (dn.min(), np.median(dn), dn.max())],
                       "forward_mm_min_p50_max": [round(float(v), 3) for v in (fz.min(), np.median(fz), fz.max())],
                       "field": {"x_crop_px": [round(float(v), 2) for v in xg], "down_crop_px": [round(float(v), 4) for v in dg],
                                 "forward_mm": [round(float(v), 4) for v in fz_g]},
                       "bounds_from_the_views": [int(len(LO)), int(len(HI))],
                       "short_below_px_p99_max": [round(float(np.percentile(s_lo, 99)), 2), round(float(s_lo.max()), 2)] if len(s_lo) else None,
                       "over_above_px_p99_max": [round(float(np.percentile(s_hi, 99)), 2), round(float(s_hi.max()), 2)] if len(s_hi) else None,
                       "lower_ink_under_upper_ink_share_front": round(float(cov.mean()), 3),
                       "band_in_front_mm_min_p10_p50_max": [round(float(v), 3) for v in
                                                            [gap_after.min()] + list(np.percentile(gap_after, (10, 50))) + [gap_after.max()]] if cov.any() else None}
        offs[n] = offs[n] + add
        rec["targets"][n] = trec
    return rec


TUCK_X_MARGIN_PX = 3.0
TUCK_DEPTH_MM = 0.30
TUCK_DEPTH_SLOPE_MM = 0.30
TUCK_DEPTH_CAP_MM = 6.0


def tuck_lower_smooth(Vl, F, offs, pose, H, W, U, ink_m, mid_x, depth_U, targets=None):
    """Tuck the lower strip under the band in offs (in place): per closed target and eye its ends are
    drawn inside the band ink's ends, it moves up by the least smooth amount that puts its ink
    within the band's ink in the views turned by SMOOTH_YAWS, and the band moves forward to
    SMOOTH_DEPTH_MM in front of it. -> a record
    """
    from scipy.spatial import cKDTree
    R, s_px = np.asarray(pose["R"], float), float(pose["s"])
    tb, bb, tl, bl, kind, eye_v, rec = lower_pieces(Vl, F, pose, H, W, U, ink_m, mid_x, depth_U)
    rec["mode"] = ("tuck: the lower strip up (margins %.1f / %.1f crop px in the views %s, slope <= %.2f), the band forward to "
                   "%.2f mm in front of it" % (SMOOTH_MARGIN_PX, SMOOTH_TOP_MARGIN_PX, list(SMOOTH_YAWS), SMOOTH_SLOPE, SMOOTH_DEPTH_MM))
    if len(tl) == 0 or len(tb) == 0:
        rec["skipped"] = "no ink on the lower or on the upper strips"
        return rec
    low_v = kind == "lower"
    up_v = kind == "upper"
    up3 = R.T @ np.array([0.0, 1.0, 0.0]) / s_px
    fwd3 = R.T @ np.array([0.0, 0.0, 1.0])
    rec["targets"] = {}
    eb = eye_v[F[tb, 0]]
    el = eye_v[F[tl, 0]]
    for n, eyes in CLOSED.items():
        if n not in offs or (targets is not None and n not in targets):
            continue
        P = Vl + offs[n]
        if eyes is None:
            mv = {e: float(np.abs(offs[n][eye_v == e]).max()) if (eye_v == e).any() else 0.0 for e in ("L", "R")}
            eyes = (max(mv, key=mv.get),)
        xb, zb = _project((bb[:, :, None] * P[F[tb]]).sum(1), pose)
        xl, zl = _project((bl[:, :, None] * P[F[tl]]).sum(1), pose)
        add = np.zeros_like(Vl)
        trec = {}
        for e in eyes:
            mb, ml = eb == e, el == e
            if not mb.any() or not ml.any():
                continue
            lo_v = (eye_v == e) & low_v
            ub_v = (eye_v == e) & up_v
            xvl, _ = _project(P[lo_v], pose)
            xvb, _ = _project(P[ub_v], pose)
            xg = np.arange(np.floor(min(float(xvl[:, 0].min()), float(xvb[:, 0].min()))) - 1.0,
                           np.ceil(max(float(xvl[:, 0].max()), float(xvb[:, 0].max()))) + 2.0, 1.0)
            right3 = R.T @ np.array([1.0, 0.0, 0.0]) / s_px
            bx0, bx1 = np.percentile(xb[mb, 0], (0.5, 99.5))
            lx0, lx1 = float(xl[ml, 0].min()), float(xl[ml, 0].max())
            xm = 0.5 * (bx0 + bx1)
            t0, t1 = bx0 + TUCK_X_MARGIN_PX, bx1 - TUCK_X_MARGIN_PX

            def squeeze(x):
                x = np.asarray(x, float).copy()
                if lx0 < t0 and lx0 < xm:
                    k = x < xm
                    x[k] = t0 + (x[k] - lx0) * (xm - t0) / max(xm - lx0, 1e-9) if TUCK_X_MARGIN_PX >= 0 else x[k]
                if lx1 > t1 and lx1 > xm:
                    k = x > xm
                    x[k] = t1 - (lx1 - x[k]) * (t1 - xm) / max(lx1 - xm, 1e-9) if TUCK_X_MARGIN_PX >= 0 else x[k]
                return x
            dxv = squeeze(xvl[:, 0]) - xvl[:, 0]
            add[lo_v] += dxv[:, None] * right3[None, :]
            xl_m = xl[ml].copy()
            xl_m[:, 0] = squeeze(xl_m[:, 0])
            xl = xl.copy()
            xl[ml] = xl_m
            fz_g = np.zeros(len(xg))
            ug = np.zeros(len(xg))
            for it in range(3):
                zb_px = (zb[mb] + np.interp(xb[mb, 0], xg, fz_g) / H_MM) * s_px
                yaws = (0.0,) if it == 0 else SMOOTH_YAWS
                XL, LO, XH, HI = _view_bounds(xb[mb, 0], xb[mb, 1], zb_px, xl[ml, 0], xl[ml, 1], zl[ml] * s_px, xb[mb, 0], yaws,
                                              SMOOTH_MARGIN_PX, SMOOTH_TOP_MARGIN_PX, xfl=xl[ml, 0])
                ug, s_lo, s_hi = _smooth_move(xg, XL, LO, HI, xh=XH)
                yl2 = xl[ml, 1] - np.interp(xl[ml, 0], xg, ug)
                d_, j_ = cKDTree(xb[mb]).query(np.stack([xl[ml, 0], yl2], 1), k=1)
                cov = d_ <= 0.7
                gap = (zb[mb][j_] - zl[ml]) * H_MM
                need = SMOOTH_DEPTH_MM - gap
                if cov.any():
                    e0 = np.floor(xl[ml][cov, 0].min())
                    ic = np.floor(xl[ml][cov, 0] - e0).astype(int)
                    gk, jk = _group_pick(ic, need[cov])
                    fz_g, _, _ = _smooth_move(xg, xl[ml][cov, 0][jk], need[cov][jk], None, slope=SMOOTH_FWD_SLOPE_MM,
                                              cap=SMOOTH_FWD_CAP_MM)
            add[lo_v] += np.interp(xvl[:, 0], xg, ug)[:, None] * up3[None, :]
            add[ub_v] += (np.interp(xvb[:, 0], xg, fz_g) / H_MM)[:, None] * fwd3[None, :]
            gap_after = (gap + np.interp(xb[mb][j_, 0], xg, fz_g))[cov] if cov.any() else np.zeros(0)
            un = np.interp(xvl[:, 0], xg, ug)
            fzb = np.interp(xvb[:, 0], xg, fz_g)
            trec[e] = {"lower_in_sideways_crop_px_max": round(float(np.abs(dxv).max()), 2),
                       "lower_up_crop_px_min_p50_max": [round(float(v), 2) for v in (un.min(), np.median(un), un.max())],
                       "band_forward_mm_min_p50_max": [round(float(v), 3) for v in (fzb.min(), np.median(fzb), fzb.max())],
                       "short_below_px_max": round(float(s_lo.max()), 2) if len(s_lo) else None,
                       "over_above_px_max": round(float(s_hi.max()), 2) if len(s_hi) else None,
                       "band_in_front_mm_min_p10_p50": [round(float(v), 3) for v in [gap_after.min()] + list(np.percentile(gap_after, (10, 50)))] if len(gap_after) else None}
        offs[n] = offs[n] + add
        rec["targets"][n] = trec
    return rec


def add_cover_field(V, offs, pose, mid_x, rec):
    """Add band_cover_offsets_smooth's move (down and forward along the eye, the 'field' of its
    record) to another sheet's closed targets in offs (the eyelash: its lashes stay on the band):
    each vertex by its own x in the drawing camera's image of the closed state, the eye by mid_x;
    constant beyond the field's ends. -> a record
    """
    R, s_px = np.asarray(pose["R"], float), float(pose["s"])
    down3 = R.T @ np.array([0.0, -1.0, 0.0]) / s_px
    fwd3 = R.T @ np.array([0.0, 0.0, 1.0])
    out = {}
    for n, trec in (rec or {}).get("targets", {}).items():
        if n not in offs:
            continue
        xy, _ = _project(V + offs[n], pose)
        eye = np.where(xy[:, 0] < mid_x, "L", "R")
        add = np.zeros_like(V)
        r_ = {}
        for e, t in trec.items():
            f = t.get("field")
            sel = eye == e
            if not f or not sel.any():
                continue
            xg = np.asarray(f["x_crop_px"], float)
            dn = np.interp(xy[sel, 0], xg, np.asarray(f["down_crop_px"], float))
            fz = np.interp(xy[sel, 0], xg, np.asarray(f["forward_mm"], float))
            add[sel] = dn[:, None] * down3[None, :] + (fz / H_MM)[:, None] * fwd3[None, :]
            r_[e] = {"vertices": int(sel.sum()), "down_crop_px_max": round(float(dn.max()), 2),
                     "forward_mm_min_max": [round(float(fz.min()), 3), round(float(fz.max()), 3)]}
        offs[n] = offs[n] + add
        out[n] = r_
    return out


def _area2(P, F):
    return 0.5 * ((P[F[:, 1], 0] - P[F[:, 0], 0]) * (P[F[:, 2], 1] - P[F[:, 0], 1]) - (P[F[:, 1], 1] - P[F[:, 0], 1]) * (P[F[:, 2], 0] - P[F[:, 0], 0]))


def turned_over(Vl, F, D, inked, weights=np.round(np.arange(0.1, 1.01, 0.1), 1)):
    """The faces (inked) whose projection onto the model's x, y turns over against the neutral face at any of the
    weights of the displacement D -> bool per face, the first weight per face (nan where none).
    """
    A0 = _area2(Vl, F)
    ok = inked & (np.abs(A0) > 1e-12)
    fl = np.zeros(len(F), bool)
    first = np.full(len(F), np.nan)
    for w in weights:
        f = ok & (np.sign(_area2(Vl + w * D, F)) != np.sign(A0))
        first[f & ~fl] = w
        fl |= f
    return fl, first


def unfold_offsets(Vl, F, D, inked, max_rounds=12, sweeps=300, grow=True, xy_only=False):
    """Unfold a target's displacement D: on the faces that turn over (and a ring of their neighbours,
    wider each round) it is replaced by the harmonic fill of the displacement round them (Jacobi
    sweeps of the 1-ring mean, the vertices outside held), until none turns over at the weights 0.1 ..
    1.0 or max_rounds. -> D, record
    """
    n = len(Vl)
    E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    E = np.unique(np.sort(np.concatenate([E, E[:, ::-1]]), 1), axis=0)
    a, b = np.concatenate([E[:, 0], E[:, 1]]), np.concatenate([E[:, 1], E[:, 0]])
    deg = np.maximum(np.bincount(a, minlength=n), 1).astype(np.float64)
    D = D.copy()
    fl, first = turned_over(Vl, F, D, inked)
    rec = {"turned_faces_before": int(fl.sum()), "first_weight_before": (float(np.nanmin(first)) if fl.any() else None)}
    R = np.zeros(n, bool)
    rounds = 0
    while fl.any() and rounds < max_rounds:
        rounds += 1
        R[np.unique(F[fl])] = True
        for _ in range((1 + rounds // 3) if grow else (rounds // 4)):
            g = R.copy()
            np.logical_or.at(g, a, R[b])
            R = g
        cols = slice(0, 2) if xy_only else slice(0, 3)
        for _ in range(sweeps):
            s_ = np.zeros_like(D)
            np.add.at(s_, a, D[b])
            D[R, cols] = (s_ / deg[:, None])[R, cols]
        fl, first = turned_over(Vl, F, D, inked)
    rec.update(rounds=rounds, vertices_refilled=int(R.sum()), turned_faces_after=int(fl.sum()))
    return D, rec


def lower_first(F, Vl, pose, mid_x):
    """The faces reordered: every lower-strip triangle before every upper-strip triangle, so that an engine
    without depth write paints the band over the lower line. -> faces, number of lower-strip triangles
    """
    kind, _ = strips(Vl, F, pose, mid_x)
    low = kind[F[:, 0]] == "lower"
    return np.concatenate([F[low], F[~low]]), int(low.sum())
