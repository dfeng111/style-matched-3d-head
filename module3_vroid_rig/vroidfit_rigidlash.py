"""Rigid lashes (--lash-rigid trans|rot): in the closed targets that --shrink-tail changes, every lash of the
eyelash sheet moves as one rigid piece with the band at its root.

A lash is a connected piece of the sheet's ink with every vertex of the triangles it touches (pieces sharing a
vertex merge into one group); its root is the mean 3D point of its ink texels whose front projection at rest
lies within 1 crop px of the band ink's edge. trans: every vertex of the group moves by the eyeline's closed
offset at the band point closest to the root; rot: it also turns with that band triangle (the rotation part of
its deformation gradient rest -> closed) about the band point.
"""
import numpy as np
from scipy import ndimage
import sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / _d) for _d in ("module1_perception", "module2_vroid_fitter", "module3_vroid_rig", "module4_skin_bake", "evaluation") if str(Path(__file__).resolve().parents[1] / _d) not in sys.path]

H_MM = 243.2


def lash_groups(V, F, UV, alpha, tex, thr=0.5, min_texels=20):
    """Split the eyelash sheet's ink (alpha >= thr) into connected pieces (those under min_texels left
    out) and group the vertices of the triangles they touch; a vertex touching two pieces merges them
    into one group. Returns the per-vertex group id (-1: no ink), groups {g: [piece labels]}, the
    raster (fid, bary, lab) and a record.
    """
    from vroidfit_tex_util import raster_uv
    w, h = tex
    uvf = UV[F].copy()
    uvf[..., 1] = 1.0 - uvf[..., 1]
    uvs = uvf.copy()
    uvs[..., 1] = uvs[..., 1] * (h / w) + (1 - h / w)
    fid_sq, bary_sq = raster_uv(uvs, w)
    fid, bary = fid_sq[:h], bary_sq[:h]
    del fid_sq, bary_sq
    ink = np.asarray(alpha) >= thr
    lab, n = ndimage.label(ink, structure=np.ones((3, 3)))
    sizes = ndimage.sum(ink, lab, range(1, n + 1)) if n else np.zeros(0)
    keep = [i + 1 for i in range(n) if sizes[i] >= min_texels]
    crumbs = [int(sizes[i]) for i in range(n) if sizes[i] < min_texels]
    m = (lab > 0) & (fid >= 0) & np.isin(lab, keep)
    pairs = np.unique(np.stack([fid[m], lab[m]], 1), axis=0)
    par = {l: l for l in keep}

    def find(a):
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a
    vlab = {}
    for f, l in pairs:
        for v in F[f]:
            vlab.setdefault(int(v), set()).add(int(l))
    merged = []
    for v, ls in vlab.items():
        ls = sorted(ls)
        for l in ls[1:]:
            a, b = find(ls[0]), find(l)
            if a != b:
                par[b] = a
                merged.append([int(ls[0]), int(l)])
    roots = sorted({find(l) for l in keep})
    gid = {r: i for i, r in enumerate(roots)}
    groups = {gid[r]: [l for l in keep if find(l) == r] for r in roots}
    vg = -np.ones(len(V), np.int64)
    for v, ls in vlab.items():
        vg[v] = gid[find(next(iter(ls)))]
    rec = {"pieces": len(keep), "piece_texels": [int(sizes[l - 1]) for l in keep], "crumbs_left_out_texels": crumbs,
           "groups": len(groups), "pieces_merged_by_a_shared_vertex": merged,
           "vertices_in_lashes": int((vg >= 0).sum()), "vertices": int(len(V))}
    return vg, groups, (fid, bary, lab), rec


def lash_roots(V, F, groups, raster, pose, band_U, U):
    """The root (3D, rest) of every group: the mean of its ink texels within 1 crop px of the band
    ink's edge in the front view (else the texel nearest the edge). Returns {group: (root, edge
    distance in crop px, texels)}.
    """
    from vroidfit_tex_util import project_np
    fid, bary, lab = raster
    sd = (ndimage.distance_transform_edt(~band_U) - ndimage.distance_transform_edt(band_U)) / float(U)
    H4, W4 = band_U.shape
    out = {}
    for g, ls in groups.items():
        m = np.isin(lab, ls) & (fid >= 0)
        ys, xs = np.nonzero(m)
        P = (bary[ys, xs][:, :, None] * V[F[fid[ys, xs]]]).sum(1)
        xy, _ = project_np(P.astype(np.float32), pose)
        cx = np.clip(np.round((xy[:, 0] + 0.5) * U - 0.5).astype(int), 0, W4 - 1)
        cy = np.clip(np.round((xy[:, 1] + 0.5) * U - 0.5).astype(int), 0, H4 - 1)
        s = sd[cy, cx]
        near = np.abs(s) <= 1.0
        if near.any():
            out[g] = (P[near].mean(0), round(float(np.abs(s[near]).mean()), 2), int(near.sum()))
        else:
            k = int(np.argmin(np.abs(s)))
            out[g] = (P[k], round(float(s[k]), 2), 1)
    return out


def _rotation(Tr, Tc):
    """The rotation part of the deformation gradient of a triangle, rest Tr (3,3) -> closed Tc (3,3)."""
    def frame(T):
        e1, e2 = T[1] - T[0], T[2] - T[0]
        n = np.cross(e1, e2)
        n /= max(np.linalg.norm(n), 1e-30)
        return np.stack([e1, e2, n * np.sqrt(max(np.linalg.norm(np.cross(e1, e2)), 1e-30))], 1)
    Fd = frame(Tc) @ np.linalg.inv(frame(Tr))
    u, _, vt = np.linalg.svd(Fd)
    R = u @ vt
    if np.linalg.det(R) < 0:
        u[:, -1] *= -1
        R = u @ vt
    return R


def kabsch(P, Q, w=None):
    """The rigid motion (R, t) best taking P onto Q (rows), weighted least squares; no reflection."""
    P, Q = np.asarray(P, float), np.asarray(Q, float)
    w = np.ones(len(P)) if w is None else np.asarray(w, float)
    w = w / w.sum()
    cp, cq = (w[:, None] * P).sum(0), (w[:, None] * Q).sum(0)
    Hm = ((P - cp) * w[:, None]).T @ (Q - cq)
    U_, _, Vt = np.linalg.svd(Hm)
    d = np.sign(np.linalg.det(Vt.T @ U_.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U_.T
    return R, cq - R @ cp


def umeyama(P, Q, w=None):
    """The similarity (s, R, t) best taking P onto Q (rows), weighted least
    squares; no reflection: Q ~ s R P + t.
    """
    P, Q = np.asarray(P, float), np.asarray(Q, float)
    w = np.ones(len(P)) if w is None else np.asarray(w, float)
    w = w / w.sum()
    cp, cq = (w[:, None] * P).sum(0), (w[:, None] * Q).sum(0)
    Pc, Qc = P - cp, Q - cq
    Hm = (Pc * w[:, None]).T @ Qc
    U_, S_, Vt = np.linalg.svd(Hm)
    d = np.sign(np.linalg.det(Vt.T @ U_.T))
    Dm = np.diag([1.0, 1.0, d])
    R = Vt.T @ Dm @ U_.T
    var = float((w[:, None] * Pc * Pc).sum())
    s = float(np.trace(np.diag(S_) @ Dm)) / max(var, 1e-30)
    return s, R, cq - s * R @ cp


def procrustes2d(A, B):
    """The 2D rigid motion (theta, centre, shift) best taking points A (m,2) onto B (m,2): B ~ Rot(theta)(A - c)
    + c + shift; one point: a shift only.
    """
    A, B = np.asarray(A, float), np.asarray(B, float)
    ca, cb = A.mean(0), B.mean(0)
    if len(A) < 2:
        return 0.0, ca, cb - ca
    Ac, Bc = A - ca, B - cb
    th = float(np.arctan2((Ac[:, 0] * Bc[:, 1] - Ac[:, 1] * Bc[:, 0]).sum(), (Ac * Bc).sum()))
    return th, ca, cb - ca


def apply2d(Y, pose, th, c, shift):
    """Apply a rigid motion of the front image (rotation th about c, then + shift; crop px) to 3D points Y
    (model), keeping their depth along the view ray (the drawing camera is orthographic).
    """
    R = np.asarray(pose["R"], float)
    s, tx, ty = float(pose["s"]), float(pose["tx"]), float(pose["ty"])
    Vc = Y @ R.T
    x, y = Vc[:, 0] * s + tx, -Vc[:, 1] * s + ty
    dx, dy = x - c[0], y - c[1]
    co, si = np.cos(th), np.sin(th)
    x2, y2 = c[0] + co * dx - si * dy + shift[0], c[1] + si * dx + co * dy + shift[1]
    Vc2 = np.stack([(x2 - tx) / s, -(y2 - ty) / s, Vc[:, 2]], 1)
    return Vc2 @ R


def piece_roots(V, F, groups, raster, pose, band_U, U):
    """The lash roots per piece (not per merged group): {piece label: (root 3D, edge distance, texels)}."""
    pieces = {l: [l] for ls in groups.values() for l in ls}
    return lash_roots(V, F, pieces, raster, pose, band_U, U)


def rigid_offsets(V, offs, vg, roots, EV, EF_up, Eoffs, targets, mode, closest_tri_bary):
    """Change offs {target: (n,3)} of the eyelash sheet in place for the targets: every vertex of
    group g moves with the band point closest to its root (mode 'rot': also turned with that
    band triangle). Returns a record.
    """
    rec = {}
    gl = sorted(roots)
    R3 = np.stack([roots[g][0] for g in gl])
    tb, bb, dist = closest_tri_bary(R3, EV, EF_up)
    for n in targets:
        if n not in offs or n not in Eoffs:
            continue
        r_n = {}
        for i, g in enumerate(gl):
            tri = EF_up[tb[i]]
            Bp = (bb[i][:, None] * EV[tri]).sum(0)
            d = (bb[i][:, None] * Eoffs[n][tri]).sum(0)
            idx = np.nonzero(vg == g)[0]
            X = V[idx]
            if mode == "rot":
                R = _rotation(EV[tri], EV[tri] + Eoffs[n][tri])
                Y = (Bp + d)[None, :] + (X - Bp[None, :]) @ R.T
                ang = float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))
            else:
                Y = X + d[None, :]
                ang = 0.0
            old = offs[n][idx].copy()
            offs[n][idx] = Y - X
            r_n[str(g)] = {"vertices": int(len(idx)), "root_to_band_mm": round(float(dist[i] * H_MM), 2),
                           "d_mm": round(float(np.linalg.norm(d) * H_MM), 2), "turn_deg": round(ang, 1),
                           "changed_from_before_mm_max": round(float(np.linalg.norm(offs[n][idx] - old, axis=1).max() * H_MM), 2)}
        rec[n] = r_n
    return rec
