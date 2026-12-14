"""Carry VRoid's line layers (the alpha-blended eyeline, eyelash and brow layers over the
face skin) onto the fitted head.

Each layer vertex is bound to the closest triangle of VRoid's face skin and placed with it on the fitted
head, just above the skin; in expressions the eye layers ride the eye rim and the brows follow the skin
plus VRoid's own layer motion. The cleaned drawing's ink is projected through the drawing's camera onto
the layers' own UVs (2048 x 512 RGBA).

Writes: <out>/<stem>/layers.npz, layers.json, eyeline.png, eyelash.png (brow.png with --brow)
Usage:  python module3_vroid_rig/vroidfit_layers.py --asm-dir <dir> --m3-dir <dir> --out <dir> [--brow] [<stem> ...]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / _d) for _d in ("module1_perception", "module2_vroid_fitter", "module3_vroid_rig", "module4_skin_bake", "evaluation") if str(Path(__file__).resolve().parents[1] / _d) not in sys.path]
import vroidfit_common as vc  # noqa: E402
from vroidfit_morphs import read_glb, accessor, VRM, PRESETS  # noqa: E402

LAYERS = {"eyeline": 2, "eyelash": 3, "brow": 4}
SKIN_PRIM = 7
GAP = 0.3 / 243.2
FLAT = {"eyeline": 0.3 / 243.2, "eyelash": 0.6 / 243.2, "brow": 0.3 / 243.2}
TEX = (2048, 512)
RIM_PUSH = True
RIM_HANDLE_MM = 99.0
RIM_SMOOTH_DEG = 3
EXPR = ["blink", "blink_l", "blink_r", "a", "i", "u", "e", "o", "joy", "angry", "sorrow", "fun", "surprised"]


def load_vroid():
    """Load VRoid's Face vertex buffer in the template frame, the skin triangles, the layers (faces, UVs) and all
    expression offsets (template frame).
    """
    g, b = read_glb(VRM)
    mesh = next(m for m in g["meshes"] if m.get("name") == "Face.baked")
    prims = mesh["primitives"]
    P = accessor(g, b, prims[SKIN_PRIM]["attributes"]["POSITION"])
    T = np.load(vc.OUT / "template_full.npz", allow_pickle=True)
    H, centre = float(T["H_m"]), T["centre"]
    flip = np.array([-1.0, 1.0, -1.0])
    Pn = (P * flip - centre) / H
    out = {"P": Pn, "H": H}
    out["skin_F"] = accessor(g, b, prims[SKIN_PRIM]["indices"]).astype(np.int64).reshape(-1, 3)
    for nm, k in LAYERS.items():
        pr = prims[k]
        assert pr["attributes"]["POSITION"] == prims[SKIN_PRIM]["attributes"]["POSITION"]
        out[nm + "_F"] = accessor(g, b, pr["indices"]).astype(np.int64).reshape(-1, 3)
        out[nm + "_UV"] = accessor(g, b, pr["attributes"]["TEXCOORD_0"])
    out["offs"] = {n: accessor(g, b, prims[SKIN_PRIM]["targets"][PRESETS[n]]["POSITION"]) * flip / H for n in EXPR}
    return out


def closest_on_triangles(X, A, B, C):
    """Closest point on its triangle (A, B, C) for each point of X (Ericson's region test).
    Returns barycentrics (u, v, w).
    """
    ab, ac, ap = B - A, C - A, X - A
    d1, d2 = (ab * ap).sum(1), (ac * ap).sum(1)
    bp = X - B
    d3, d4 = (ab * bp).sum(1), (ac * bp).sum(1)
    cp = X - C
    d5, d6 = (ab * cp).sum(1), (ac * cp).sum(1)
    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc_ = d1 * d4 - d3 * d2
    n = len(X)
    bary = np.zeros((n, 3))
    denom = np.maximum(va + vb + vc_, 1e-30)
    v_in, w_in = vb / denom, vc_ / denom
    bary[:] = np.stack([1 - v_in - w_in, v_in, w_in], 1)
    m = (d1 <= 0) & (d2 <= 0)
    bary[m] = [1, 0, 0]
    m2 = (d3 >= 0) & (d4 <= d3)
    bary[m2] = [0, 1, 0]
    m3 = (d6 >= 0) & (d5 <= d6)
    bary[m3] = [0, 0, 1]
    m4 = (vc_ <= 0) & (d1 >= 0) & (d3 <= 0) & ~(m | m2 | m3)
    t = d1 / np.maximum(d1 - d3, 1e-30)
    bary[m4] = np.stack([1 - t[m4], t[m4], np.zeros(m4.sum())], 1)
    m5 = (vb <= 0) & (d2 >= 0) & (d6 <= 0) & ~(m | m2 | m3 | m4)
    t = d2 / np.maximum(d2 - d6, 1e-30)
    bary[m5] = np.stack([1 - t[m5], np.zeros(m5.sum()), t[m5]], 1)
    m6 = (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0) & ~(m | m2 | m3 | m4 | m5)
    t = (d4 - d3) / np.maximum((d4 - d3) + (d5 - d6), 1e-30)
    bary[m6] = np.stack([np.zeros(m6.sum()), 1 - t[m6], t[m6]], 1)
    return bary


def frame(Vt):
    """Per triangle (n, 3, 3) of corners: the 3x3 frame [e1, e2, unit normal]."""
    e1, e2 = Vt[:, 1] - Vt[:, 0], Vt[:, 2] - Vt[:, 0]
    nn = np.cross(e1, e2)
    nn /= np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-30)
    return np.stack([e1, e2, nn], 2)


def bind(X, Vs, Fs, k=24):
    """Bind the layer vertices X (n, 3) to the skin (positions Vs, triangles Fs, template frame): for each vertex
    the closest skin triangle (among the k nearest by centroid), the barycentrics of the closest point and the
    remainder in that triangle's frame (coefficients on e1, e2, n).
    """
    cen = Vs[Fs].mean(1)
    _, cand = cKDTree(cen).query(X, k=k)
    best = np.full(len(X), -1)
    bestd = np.full(len(X), np.inf)
    bestb = np.zeros((len(X), 3))
    for j in range(k):
        f = cand[:, j]
        tri = Vs[Fs[f]]
        bb = closest_on_triangles(X, tri[:, 0], tri[:, 1], tri[:, 2])
        Pc = (bb[:, :, None] * tri).sum(1)
        d = np.linalg.norm(X - Pc, axis=1)
        m = d < bestd
        best[m], bestd[m], bestb[m] = f[m], d[m], bb[m]
    tri = Vs[Fs[best]]
    S = (bestb[:, :, None] * tri).sum(1)
    M = frame(tri)
    coef = np.linalg.solve(M, (X - S)[..., None])[..., 0]
    return {"tri": best, "bary": bestb, "coef": coef, "dist": bestd}


def place(bd, Vs, Fs, gap=GAP, flat=None):
    """The bound points on another state of the same skin (fitted / symmetrized), heights at least `gap`; with
    `flat` every height is that value (the layer laid on the skin).
    """
    tri = Vs[Fs[bd["tri"]]]
    S = (bd["bary"][:, :, None] * tri).sum(1)
    M = frame(tri)
    c = bd["coef"].copy()
    c[:, 2] = flat if flat is not None else np.maximum(c[:, 2], gap)
    return S + np.einsum("nij,nj->ni", M, c)


def layer_offsets(bd, Fs, Vt_s, Vf_s, Dt_skin, Df_skin, Dt_layer):
    """Offset of a bound layer vertex on the fitted head: the fitted skin's offset at the bound point + VRoid's
    layer offset relative to VRoid's skin there, through the triangle frame template -> fitted.
    """
    b, f = bd["bary"], Fs[bd["tri"]]
    Df_at = (b[:, :, None] * Df_skin[f]).sum(1)
    Dt_at = (b[:, :, None] * Dt_skin[f]).sum(1)
    Mt, Mf = frame(Vt_s[f]), frame(Vf_s[f])
    rel = np.linalg.solve(Mt, (Dt_layer - Dt_at)[..., None])[..., 0]
    return Df_at + np.einsum("nij,nj->ni", Mf, rel)


def rim_arcs(V, side):
    """The eye rim of one side (template rows, ordered) split at its two x-extremes into the upper and the lower
    arc (row arrays running the same way, outer -> inner or inner -> outer).
    """
    t = np.load(vc.TPL, allow_pickle=True)
    loop = vc.ordered_loop(None, t["eye_rim_edges_xneg" if side < 0 else "eye_rim_edges_xpos"])
    P = V[loop]
    i0, i1 = int(np.argmin(P[:, 0])), int(np.argmax(P[:, 0]))
    n = len(loop)
    a = loop[[(i0 + k) % n for k in range(((i1 - i0) % n) + 1)]]
    b = loop[[(i1 + k) % n for k in range(((i0 - i1) % n) + 1)]][::-1]
    return (a, b) if V[a, 1].mean() > V[b, 1].mean() else (b, a)


def _closest_on_polyline(X, P):
    A, AB = P[:-1], P[1:] - P[:-1]
    t = np.einsum("nmk,mk->nm", X[:, None] - A[None], AB) / np.maximum((AB ** 2).sum(1), 1e-30)[None]
    t = np.clip(t, 0.0, 1.0)
    d = np.linalg.norm(X[:, None] - (A[None] + t[..., None] * AB[None]), axis=2)
    i = np.argmin(d, 1)
    return i, t[np.arange(len(X)), i], d[np.arange(len(X)), i]


def arap(X, F, hid, hpos, Y0, iters=20):
    """As-rigid-as-possible deformation of a small triangle mesh (uniform edge weights, local-global, Sorkine &
    Alexa 2007): rest X, handles hid held at hpos, start Y0. Components without a handle keep Y0.
    """
    import scipy.sparse as sp
    from scipy.sparse.linalg import factorized
    from scipy.sparse.csgraph import connected_components
    n = len(X)
    E = np.unique(np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1), axis=0)
    A = sp.coo_matrix((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), shape=(n, n)).tocsr()
    ncomp, comp = connected_components(A, directed=False)
    fixed = np.zeros(n, bool)
    fixed[hid] = True
    for c in range(ncomp):
        m = comp == c
        if not fixed[m].any():
            fixed[m] = True
    Y = Y0.copy()
    Y[hid] = hpos
    free = np.nonzero(~fixed)[0]
    if len(free) == 0:
        return Y
    deg = np.asarray(A.sum(1)).ravel()
    L = (sp.diags(deg) - A).tocsr()
    solve = factorized(L[free][:, free].tocsc())
    Lfx = L[free][:, np.nonzero(fixed)[0]]
    nbr = [A.indices[A.indptr[i]:A.indptr[i + 1]] for i in range(n)]
    for _ in range(iters):
        R = np.zeros((n, 3, 3))
        for i in range(n):
            j = nbr[i]
            if len(j) == 0:
                R[i] = np.eye(3)
                continue
            S = (X[i] - X[j]).T @ (Y[i] - Y[j])
            U, _, Vt = np.linalg.svd(S)
            Ri = Vt.T @ U.T
            if np.linalg.det(Ri) < 0:
                Vt[-1] *= -1
                Ri = Vt.T @ U.T
            R[i] = Ri
        b = np.zeros((n, 3))
        for i in range(n):
            j = nbr[i]
            b[i] = 0.5 * np.einsum("kab,kb->a", R[i][None] + R[j], X[i] - X[j])
        rhs = b[free] - Lfx @ Y[fixed]
        for k in range(3):
            Y[free, k] = solve(rhs[:, k])
    return Y


def rim_offsets(Xl, Vf, mo, names, upper_only, bd, Fs, flat, Fl=None, handle_mm=None):
    """Expression offsets of an eye layer riding the eye rim: each vertex moves with its nearest rim point (upper
    arc only with upper_only); vertices past the corners or beyond handle_mm follow by ARAP; every vertex over
    the skin stays at least `flat` above its bound skin triangle. Returns {expression: offsets (n, 3)}.
    """
    side = np.where(Xl[:, 0] < 0, -1, 1)
    plan = []
    for s in (-1, 1):
        ids = np.nonzero(side == s)[0]
        if len(ids) == 0:
            continue
        up, lo = rim_arcs(Vf, s)
        iu, tu, du = _closest_on_polyline(Xl[ids], Vf[up])
        if upper_only:
            plan.append((ids, up, iu, tu, du))
            continue
        il, tl, dl = _closest_on_polyline(Xl[ids], Vf[lo])
        m = du <= dl
        plan.append((ids[m], up, iu[m], tu[m], du[m]))
        plan.append((ids[~m], lo, il[~m], tl[~m], dl[~m]))
    over_skin = np.abs(bd["coef"][:, :2]).sum(1) < 1e-6

    def at_fraction(P, s):
        """Points at arc-length fractions s along the polyline P."""
        seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        q = s * cum[-1]
        j = np.clip(np.searchsorted(cum, q, side="right") - 1, 0, len(seg) - 1)
        tt = np.clip((q - cum[j]) / np.maximum(seg[j], 1e-30), 0.0, 1.0)
        return P[j] + tt[:, None] * (P[j + 1] - P[j])

    handle_mm = RIM_HANDLE_MM if handle_mm is None else handle_mm
    frac = []
    handle = np.zeros(len(Xl), bool)
    for ids, arc, i, t, dd in plan:
        seg = np.linalg.norm(np.diff(Vf[arc], axis=0), axis=1)
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        s_ = (cum[i] + t * seg[i]) / cum[-1]
        frac.append(s_)
        handle[ids] = (dd * 243.2 <= handle_mm) & (s_ > 0.0) & (s_ < 1.0)
    out = {}
    for n in names:
        V1 = Vf + mo[n].astype(np.float64)[:len(Vf)]
        D = np.zeros_like(Xl)
        for (ids, arc, i, t, dd), s in zip(plan, frac):
            if RIM_SMOOTH_DEG > 0:
                seg = np.linalg.norm(np.diff(Vf[arc], axis=0), axis=1)
                sk = np.concatenate([[0.0], np.cumsum(seg)]) / seg.sum()
                Dk = V1[arc] - Vf[arc]
                coef = np.polynomial.polynomial.polyfit(sk, Dk, RIM_SMOOTH_DEG)
                D[ids] = np.polynomial.polynomial.polyval(s, coef).T
            else:
                D[ids] = at_fraction(V1[arc], s) - at_fraction(Vf[arc], s)
        if Fl is not None and handle.any():
            hid = np.nonzero(handle)[0]
            D = arap(Xl, Fl, hid, Xl[hid] + D[hid], Xl + D) - Xl
        tri = V1[Fs[bd["tri"]]]
        S = (bd["bary"][:, :, None] * tri).sum(1)
        nn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        nn /= np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-30)
        h = ((Xl + D - S) * nn).sum(1)
        push = np.where(over_skin & RIM_PUSH, np.maximum(flat - h, 0.0), 0.0)
        out[n] = D + push[:, None] * nn
    return out


def template_rows_of_vroid(Pn):
    """Template rows (the assembled head's row order) of VRoid's face / ear / mouth
    vertices, matched by position.
    """
    T = np.load(vc.OUT / "template_full.npz", allow_pickle=True)
    Vt = T["V"].astype(np.float64)
    rows = np.unique(np.concatenate([T[f"{p}_l2g"] for p in ("face", "ear", "mouth")]))
    d, j = cKDTree(Pn).query(Vt[rows])
    ok = d < 1e-5
    v2r = -np.ones(len(Pn), np.int64)
    v2r[j[ok]] = rows[ok]
    return v2r, Vt


def build(stem, asm_dir, vro=None, which=("eyeline", "eyelash", "brow"), follow="rim"):
    """Rest positions and expression offsets of the layers on one head (asm_dir/<stem>: asm.npz + morphs.npz).
    follow = "rim": the eye layers ride the rim (rim_offsets); "vroid": the skin's offset at the bound point +
    VRoid's own layer motion (layer_offsets; the brows always).
    """
    vro = vro or load_vroid()
    v2r, Vt = template_rows_of_vroid(vro["P"])
    sF = vro["skin_F"]
    keep = (v2r[sF] >= 0).all(1)
    Fs = v2r[sF[keep]]
    z = np.load(Path(asm_dir) / stem / "asm.npz", allow_pickle=True)
    Vf = z["V"].astype(np.float64)
    mo = np.load(Path(asm_dir) / stem / "morphs.npz")
    nrow = len(Vt)
    Dt_skin = {n: np.zeros((nrow, 3)) for n in EXPR}
    ok = v2r >= 0
    for n in EXPR:
        Dt_skin[n][v2r[ok]] = vro["offs"][n][ok]
    out, rec = {}, {}
    for nm in which:
        Fl = vro[nm + "_F"]
        used = np.unique(Fl)
        X = vro["P"][used]
        bd = bind(X, Vt, Fs)
        Vl = place(bd, Vf, Fs, flat=FLAT[nm])
        if follow == "rim" and nm in ("eyelash", "eyeline"):
            offs = rim_offsets(Vl, Vf, mo, EXPR, (nm == "eyelash"), bd, Fs, FLAT[nm], Fl=np.searchsorted(used, Fl))
        else:
            offs = {n: layer_offsets(bd, Fs, Vt, Vf[:nrow], Dt_skin[n], mo[n].astype(np.float64)[:nrow], vro["offs"][n][used]) for n in EXPR}
        out[nm] = {"V": Vl, "F": np.searchsorted(used, Fl), "UV": vro[nm + "_UV"][used], "offs": offs, "bind": bd, "vroid_idx": used}
        h = bd["coef"][:, 2] * 243.2
        rec[nm] = {"vertices": int(len(used)), "triangles": int(len(Fl)),
                   "height_above_vroid_skin_mm": {"min": round(float(h.min()), 3), "median": round(float(np.median(h)), 3), "max": round(float(h.max()), 3)},
                   "past_skin_edge": int((np.abs(bd["coef"][:, :2]).sum(1) > 1e-6).sum()),
                   "gap_raised": int((h < GAP * 243.2).sum()),
                   "expressions": "ride the rim (rim_offsets)" if follow == "rim" and nm in ("eyelash", "eyeline")
                   else "the skin at the bound point + VRoid's own layer motion"}
    return out, rec


def save(stem, out_dir, layers, rec):
    d = Path(out_dir) / stem
    d.mkdir(parents=True, exist_ok=True)
    arrs = {}
    for nm, L in layers.items():
        arrs[nm + "_V"] = L["V"].astype(np.float32)
        arrs[nm + "_F"] = L["F"].astype(np.int64)
        arrs[nm + "_UV"] = L["UV"].astype(np.float32)
        arrs[nm + "_vroid_idx"] = L["vroid_idx"].astype(np.int64)
        for n, o in L["offs"].items():
            arrs[f"{nm}_D_{n}"] = o.astype(np.float32)
        for k, v in L["bind"].items():
            arrs[f"{nm}_bind_{k}"] = v
    np.savez(d / "layers.npz", **arrs)
    (d / "layers.json").write_text(json.dumps(rec, indent=1))


def bake(stem, m3_dir, layers, out_dir, C=None, brow_src=None):
    """Bake the drawing's ink onto the layers' own UVs (2048 x 512 RGBA): the eyelash layer first, the eyeline
    layer where the eyelash does not cover, no ink inside the eye openings or on the silhouette band; the brow
    layer from `brow_src`. Writes <out_dir>/<stem>/<layer>.png and returns the bake record.
    """
    import vroidfit_lines as vl
    from vroidfit_tex_util import pose_tensors, project_np, raster_uv
    from PIL import ImageDraw
    params = json.loads((Path(m3_dir) / stem / "params.json").read_text())
    pose = pose_tensors(params)
    C = C or vl.clean_drawing(stem, need=("img", "ink_a", "ink_c"))
    H, W, U = C["H"], C["W"], vl.U
    outl = ndimage.zoom(C["outline"], U, order=0).astype(bool)
    openU = np.repeat(np.repeat(ndimage.binary_dilation(C["open"], iterations=2), U, 0), U, 1)
    d = Path(out_dir) / stem
    d.mkdir(parents=True, exist_ok=True)
    covered = np.zeros((H * U, W * U), bool)
    covered_skin = np.zeros((H * U, W * U), bool)
    rec = {}
    order = [nm for nm in ("eyelash", "eyeline", "brow") if nm in layers]
    for nm in order:
        L = layers[nm]
        V_, F_, UV_ = L["V"], L["F"], L["UV"]
        xy, Vc = project_np(V_.astype(np.float32), pose)
        xy = xy.astype(np.float64)
        fn = np.cross(Vc[F_[:, 1]] - Vc[F_[:, 0]], Vc[F_[:, 2]] - Vc[F_[:, 0]])
        nz = fn[:, 2] / np.maximum(np.linalg.norm(fn, axis=1), 1e-12)
        im = Image.new("L", (W * U, H * U), 0)
        dr = ImageDraw.Draw(im)
        P_ = (xy + 0.5) * U - 0.5
        for f in F_[np.abs(nz) > 0.05]:
            dr.polygon([tuple(P_[i]) for i in f], fill=255)
        foot = np.asarray(im) > 0
        w, h = TEX
        uvf = UV_[F_].copy()
        uvf[..., 1] = 1.0 - uvf[..., 1]
        fid = np.full((h, w), -1, np.int64)
        uvs = uvf.copy()
        uvs[..., 1] = uvs[..., 1] * (h / w) + (1 - h / w)
        fid_sq, bary_sq = raster_uv(uvs, w)
        fid, bary = fid_sq[:h], bary_sq[:h]
        hit = fid >= 0
        Pt = (bary[hit][:, :, None] * V_[F_[fid[hit]]]).sum(1)
        txy, _ = project_np(Pt.astype(np.float32), pose)
        fx = (txy[:, 0] + 0.5) * U - 0.5
        fy = (txy[:, 1] + 0.5) * U - 0.5
        if nm == "brow":
            import vroidfit_brows as vbr
            a, col = vbr.sample(brow_src, fy, fx)
        else:
            a = ndimage.map_coordinates(C["ink_a"], [fy, fx], order=1, mode="constant")
            col = np.stack([ndimage.map_coordinates(C["ink_c"][..., c], [fy, fx], order=1, mode="nearest") for c in range(3)], 1)
        cx = np.clip(np.round(fx).astype(int), 0, W * U - 1)
        cy = np.clip(np.round(fy).astype(int), 0, H * U - 1)
        if nm != "brow":
            a = np.where(openU[cy, cx] | outl[cy, cx] | covered[cy, cx], 0.0, a)
        a = np.where(np.abs(nz[fid[hit]]) > 0.05, a, 0.0)
        rgba = np.zeros((h, w, 4), np.float64)
        ys, xs = np.nonzero(hit)
        rgba[ys, xs, :3] = col * 255.0
        rgba[ys, xs, 3] = np.clip(a, 0, 1) * 255.0
        have = rgba[..., 3] > 8
        if have.any():
            _, (iy, ix) = ndimage.distance_transform_edt(~have, return_indices=True)
            rgba[..., :3] = np.where(have[..., None], rgba[..., :3], rgba[iy, ix, :3])
        dist, (jy, jx) = ndimage.distance_transform_edt(~hit, return_indices=True)
        padm = (dist > 0) & (dist <= 4)
        rgba[..., 3] = np.where(padm, rgba[jy, jx, 3], rgba[..., 3])
        Image.fromarray(np.clip(rgba, 0, 255).astype(np.uint8), "RGBA").save(d / f"{nm}.png")
        if nm != "brow":
            covered |= foot
            covered_skin |= ndimage.binary_erosion(foot, iterations=U)
        rec[nm] = {"texels": int(hit.sum()), "inked_texels": int((rgba[..., 3] > 25).sum()), "footprint_px": int(foot.sum())}
    np.save(d / "layer_cover.npy", np.packbits(covered_skin))
    ink = (C["ink_a"] > 0.25) & ~openU & ~outl
    left = ink & ~covered
    win = np.zeros_like(left)
    for nm, (x0, y0, x1, y1) in C["rec"]["windows"].items():
        if nm.startswith("eye"):
            win[y0 * U:y1 * U, x0 * U:x1 * U] = True
    left &= win
    Image.fromarray((left * 255).astype(np.uint8)).resize((W, H)).save(d / "ink_left_on_skin.png")
    rec["eye_ink_left_on_skin_px_at_crop"] = int(vl.down(left.astype(float), U).__gt__(0.25).sum())
    rec["eye_ink_on_layers_px_at_crop"] = int(vl.down((ink & covered & win).astype(float), U).__gt__(0.25).sum())
    (d / "layers_bake.json").write_text(json.dumps(rec, indent=1))
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stems", nargs="*", default=["AN_A01"])
    ap.add_argument("--asm-dir", required=True)
    ap.add_argument("--m3-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-bake", action="store_true", help="write the geometry and the expression offsets only, without baking the textures")
    ap.add_argument("--brow", action="store_true", help="also bake brow.png (module3_vroid_rig/vroidfit_brows.py)")
    ap.add_argument("--follow", default="rim", choices=("rim", "vroid"),
                    help="the eye layers in expressions: rim = ride the eye rim, vroid = VRoid's own layer motion")
    args = ap.parse_args()
    vro = load_vroid()
    for s in args.stems:
        stem = vc.stem_of(s)
        layers, rec = build(stem, args.asm_dir, vro, follow=args.follow)
        save(stem, args.out, layers, rec)
        if not args.no_bake:
            bsrc = None
            if args.brow:
                import vroidfit_brows as vbr
                bsrc = vbr.brow_source(stem)
                rec["brow_source"] = bsrc["rec"]
            keep = {k: v for k, v in layers.items() if k != "brow" or bsrc is not None}
            rec["bake"] = bake(stem, args.m3_dir, keep, args.out, brow_src=bsrc)
            (Path(args.out) / stem / "layers.json").write_text(json.dumps(rec, indent=1))
        print(stem, json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
