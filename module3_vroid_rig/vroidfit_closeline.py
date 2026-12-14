"""Closed-eye morph targets of the eyeline band, rebuilt from the fitted head's upper lid margin.

Per closed target and eye, in the drawing camera's front image: the upper lid rim at rest is smoothed,
resampled by arc length (inner corner -> outer corner) and continued past both ends; each band vertex gets s
(the arc-length fraction of its nearest margin point) and t (its signed distance along the margin's normal)
and goes to (s, t) on the same rim in the expression, at the closed head's front-most depth + its own height
over the head at rest; past either corner the band keeps its open place. shrink_tail shortens the band's part
past the outer eye corner in the closed targets.
"""
import numpy as np
from scipy import ndimage
from scipy.ndimage import gaussian_filter1d
import sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / _d) for _d in ("module1_perception", "module2_vroid_fitter", "module3_vroid_rig", "module4_skin_bake", "evaluation") if str(Path(__file__).resolve().parents[1] / _d) not in sys.path]

H_MM = 243.2
SMOOTH_ROWS = 1.5
RESAMPLE = 240
EXT_FRAC = 0.6
CLOSED_CHORD = 0.15
CLOSED_SQUEEZE = 0.35
CORNER_BLEND = 0.08
KEEP_OLD_PAST_CORNER = 0.0


def _proj(P, pose):
    from vroidfit_tex_util import project_np
    xy, Vc = project_np(np.asarray(P, np.float64), pose)
    return np.asarray(xy, np.float64), np.asarray(Vc[:, 2], np.float64)


def _unproj(xy, z, pose):
    R, s = np.asarray(pose["R"], float), float(pose["s"])
    Vc = np.stack([(xy[:, 0] - pose["tx"]) / s, -(xy[:, 1] - pose["ty"]) / s, z], 1)
    return Vc @ R


def _resample(c, n=RESAMPLE):
    seg = np.linalg.norm(np.diff(c, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    u = np.linspace(0.0, cum[-1], n)
    return np.stack([np.interp(u, cum, c[:, k]) for k in range(c.shape[1])], 1), float(cum[-1])


def _extended(c2, ext_frac=EXT_FRAC, chord=0.0, squeeze=1.0):
    """A 2D polyline resampled uniformly (s 0..1), both ends continued -> points, s, unit normals (pointing to
    image 'up' on average). The continuation runs along the end tangent, or (chord > 0) along the chord of the
    last `chord` share of the curve; squeeze < 1 shortens it (s past an end covers less length).
    """
    c, L = _resample(c2)
    n = len(c)
    ds = 1.0 / (n - 1)
    k = int(round(ext_frac / ds))
    if chord > 0:
        m = max(2, int(round(chord * (n - 1))))
        t0 = c[m] - c[0]
        t1 = c[-1] - c[-1 - m]
    else:
        t0 = c[1] - c[0]
        t1 = c[-1] - c[-2]
    t0 = t0 / max(np.linalg.norm(t0), 1e-12)
    t1 = t1 / max(np.linalg.norm(t1), 1e-12)
    step = L * ds * squeeze
    pre = c[0][None, :] - t0[None, :] * (np.arange(k, 0, -1)[:, None] * step)
    post = c[-1][None, :] + t1[None, :] * (np.arange(1, k + 1)[:, None] * step)
    P = np.concatenate([pre, c, post], 0)
    s = np.concatenate([-np.arange(k, 0, -1) * ds, np.linspace(0.0, 1.0, n), 1.0 + np.arange(1, k + 1) * ds])
    T = np.gradient(P, axis=0)
    T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-12)
    N = np.stack([T[:, 1], -T[:, 0]], 1)
    if N[:, 1].mean() > 0:
        N = -N
    return P, s, N


def _nearest_param(p, P, s, N):
    """p (m,2) -> s, t on the polyline (P, s, N): the nearest segment point; t signed
    along the interpolated normal.
    """
    A, B = P[:-1], P[1:]
    AB = B - A
    best_d = np.full(len(p), np.inf)
    out_s = np.zeros(len(p))
    out_t = np.zeros(len(p))
    for i0 in range(0, len(A), 64):
        a, ab = A[i0:i0 + 64], AB[i0:i0 + 64]
        u = np.einsum("mkc,kc->mk", p[:, None, :] - a[None], ab) / np.maximum((ab ** 2).sum(1), 1e-12)[None]
        u = np.clip(u, 0.0, 1.0)
        q = a[None] + u[..., None] * ab[None]
        d = np.linalg.norm(p[:, None, :] - q, axis=2)
        j = np.argmin(d, 1)
        dj = d[np.arange(len(p)), j]
        m = dj < best_d
        if m.any():
            jj = j[m] + i0
            uu = u[np.arange(len(p)), j][m]
            best_d[m] = dj[m]
            out_s[m] = s[jj] + uu * (s[jj + 1] - s[jj])
            nn = N[jj] * (1 - uu)[:, None] + N[jj + 1] * uu[:, None]
            nn /= np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-12)
            qq = q[np.arange(len(p)), j][m]
            out_t[m] = ((p[m] - qq) * nn).sum(1)
    return out_s, out_t


def _at(P, s, N, sq):
    """The polyline point and normal at the parameters sq (linear in s)."""
    x = np.stack([np.interp(sq, s, P[:, k]) for k in range(2)], 1)
    nn = np.stack([np.interp(sq, s, N[:, k]) for k in range(2)], 1)
    nn /= np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-12)
    return x, nn


def _filled(D, xy_all, U, pad=40):
    """The depth map with its empty pixels (-inf: no surface rasterised) given the nearest valid depth, inside
    the box round the points xy_all (crop px) only.
    """
    H4, W4 = D.shape
    x0 = max(int((xy_all[:, 0].min() + 0.5) * U) - pad * U, 0); x1 = min(int((xy_all[:, 0].max() + 0.5) * U) + pad * U, W4)
    y0 = max(int((xy_all[:, 1].min() + 0.5) * U) - pad * U, 0); y1 = min(int((xy_all[:, 1].max() + 0.5) * U) + pad * U, H4)
    out = np.array(D, np.float64, copy=True)
    sub = out[y0:y1, x0:x1]
    bad = ~np.isfinite(sub)
    if bad.any() and (~bad).any():
        _, (iy, ix) = ndimage.distance_transform_edt(bad, return_indices=True)
        sub[:] = sub[iy, ix]
    return out


def _depth_at(D, xy, U):
    """The depth map D (at U x the crop's resolution, in head heights; NaN / very small where no
    surface) sampled at crop px positions.
    """
    v = ndimage.map_coordinates(D, [(xy[:, 1] + 0.5) * U - 0.5, (xy[:, 0] + 0.5) * U - 0.5], order=1, mode="nearest")
    return v


TAIL_S0, TAIL_S1 = 0.90, 1.05


def _locate2d(q, P2, F):
    """The 2D point q in the triangles (P2, F): the containing triangle (the first one; else the nearest by its
    edges) -> face row, barycentrics, how many triangles contain q.
    """
    A, B, C = P2[F[:, 0]], P2[F[:, 1]], P2[F[:, 2]]
    v0, v1, v2 = B - A, C - A, q[None, :] - A
    d00, d01, d11 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1)
    d20, d21 = (v2 * v0).sum(1), (v2 * v1).sum(1)
    den = d00 * d11 - d01 * d01
    ok = np.abs(den) > 1e-12
    dd = np.where(ok, den, 1.0)
    v = np.where(ok, (d11 * d20 - d01 * d21) / dd, -1.0)
    w = np.where(ok, (d00 * d21 - d01 * d20) / dd, -1.0)
    u = 1.0 - v - w
    inside = ok & (u >= -1e-9) & (v >= -1e-9) & (w >= -1e-9)
    if inside.any():
        j = int(np.nonzero(inside)[0][0])
        return j, np.array([u[j], v[j], w[j]]), int(inside.sum())
    best, bj, bb = np.inf, 0, None
    for j in range(len(F)):
        for a, b, ia, ib in ((A[j], B[j], 0, 1), (B[j], C[j], 1, 2), (C[j], A[j], 2, 0)):
            ab = b - a
            t = float(np.clip(((q - a) @ ab) / max(float(ab @ ab), 1e-12), 0.0, 1.0))
            d = float(np.linalg.norm(q - (a + t * ab)))
            if d < best:
                bary = np.zeros(3)
                bary[ia], bary[ib] = 1.0 - t, t
                best, bj, bb = d, j, bary
    return bj, bb, 0


def _tri_rotation(Tr, Tc):
    """The rotation part (polar decomposition) of a triangle's deformation gradient, rest
    Tr (3,3) -> deformed Tc (3,3).
    """
    def frame(T):
        e1, e2 = T[1] - T[0], T[2] - T[0]
        n = np.cross(e1, e2)
        a = max(np.linalg.norm(n), 1e-30)
        return np.stack([e1, e2, n / a * np.sqrt(a)], 1)
    Fd = frame(Tc) @ np.linalg.inv(frame(Tr))
    u, _, vt = np.linalg.svd(Fd)
    R = u @ vt
    if np.linalg.det(R) < 0:
        u[:, -1] *= -1
        R = u @ vt
    return R


def shrink_tail(Vl, F, offs, sel_band, eye_v, pose, rims, targets, k=0.15, s0=TAIL_S0, s1=TAIL_S1, sel_lower=None,
                rot_at=None):
    """Shorten the band's part past the outer eye corner in the closed targets (see _shrink_tail). With
    sel_lower (the lower strip) and rims[e]['low'] (the lower rim) the lower strip's vertices past the
    outer corner are shortened about the same anchor; rot_at = s turns the shortened part as the closed
    target turns the band at that s.
    """
    rec = _shrink_tail(Vl, F, offs, sel_band, eye_v, pose, rims, targets, k, s0, s1, sel_lower, rot_at)
    return rec


def _shrink_tail(Vl, F, offs, sel_band, eye_v, pose, rims, targets, k, s0, s1, sel_lower, rot_at):
    """Close the band's part past the outer eye corner up short. With s on the upper rim at rest
    (inner corner 0, outer corner 1), a vertex from s1 on sits at the anchor's closed place + k x
    its open offset from the anchor (the band's point at s = 1); up to s0 unchanged, a smoothstep
    between. offs changed in place. -> a record
    """
    rec = {}
    pr, _ = _proj(Vl, pose)
    for n, eyes in targets.items():
        if n not in offs:
            continue
        r_n = {}
        for e in eyes:
            if e not in rims:
                continue
            sel = sel_band & (eye_v == e)
            if not sel.any():
                continue
            m0 = gaussian_filter1d(rims[e]["rest"], SMOOTH_ROWS, axis=0, mode="nearest")
            m0[0], m0[-1] = rims[e]["rest"][0], rims[e]["rest"][-1]
            p0, _ = _proj(m0, pose)
            P0, S0, N0 = _extended(p0)
            idx = np.nonzero(sel)[0]
            sv, tv = _nearest_param(pr[idx], P0, S0, N0)
            Fb = F[sel[F].all(1)]
            j, b, n_in = _locate2d(p0[-1], pr, Fb)
            A = (b[:, None] * Vl[Fb[j]]).sum(0)
            A1 = (b[:, None] * (Vl + offs[n])[Fb[j]]).sum(0)
            Rm = np.eye(3)
            ang = 0.0
            if rot_at is not None:
                qr, _ = _at(P0, S0, N0, np.array([float(rot_at)]))
                jr, _br, _ = _locate2d(qr[0], pr, Fb)
                Rm = _tri_rotation(Vl[Fb[jr]], (Vl + offs[n])[Fb[jr]])
                ang = float(np.degrees(np.arccos(np.clip((np.trace(Rm) - 1.0) / 2.0, -1.0, 1.0))))
            O0 = {kk: v.copy() for kk, v in ((n, offs[n]),)}
            u = np.clip((sv - s0) / (s1 - s0), 0.0, 1.0)
            w = u * u * (3.0 - 2.0 * u)
            Yh = Vl[idx] + offs[n][idx]
            Yt = A1[None, :] + k * (Vl[idx] - A[None, :]) @ Rm.T
            Y = (1.0 - w)[:, None] * Yh + w[:, None] * Yt
            mv = np.linalg.norm(Y - Yh, axis=1) * H_MM
            offs[n][idx] = Y - Vl[idx]
            full = w > 0.999
            a_xy, _ = _proj(A[None], pose)
            a1_xy, _ = _proj(A1[None], pose)
            r_n[e] = {"band_vertices": int(len(idx)), "shrunk_fully": int(full.sum()), "blended": int(((w > 1e-3) & ~full).sum()),
                      "s_max": round(float(sv.max()), 3),
                      "anchor_crop_px_open_closed": [[round(float(x), 2) for x in a_xy[0]], [round(float(x), 2) for x in a1_xy[0]]],
                      "anchor_inside_band_triangles": n_in,
                      "tail_open_reach_crop_px": round(float(np.linalg.norm(pr[idx][full] - a_xy[0], axis=1).max()), 2) if full.any() else 0.0,
                      "moved_from_final7h_mm_max": round(float(mv.max()), 3)}
            if rot_at is not None:
                r_n[e]["turned_as_final7h_at_s"] = [float(rot_at), round(ang, 1)]
            if sel_lower is not None and "low" in rims[e]:
                sl = sel_lower & (eye_v == e)
                il = np.nonzero(sl)[0]
                if len(il):
                    ml = gaussian_filter1d(rims[e]["low"], SMOOTH_ROWS, axis=0, mode="nearest")
                    ml[0], ml[-1] = rims[e]["low"][0], rims[e]["low"][-1]
                    pl, _ = _proj(ml, pose)
                    PL, SL, NL = _extended(pl)
                    svl, _tvl = _nearest_param(pr[il], PL, SL, NL)
                    ul = np.clip((svl - s0) / (s1 - s0), 0.0, 1.0)
                    wl = ul * ul * (3.0 - 2.0 * ul)
                    Yhl = Vl[il] + O0[n][il]
                    Ytl = A1[None, :] + k * (Vl[il] - A[None, :]) @ Rm.T
                    Yl = (1.0 - wl)[:, None] * Yhl + wl[:, None] * Ytl
                    offs[n][il] = Yl - Vl[il]
                    r_n[e]["lower_strip"] = {"vertices": int(len(il)), "shrunk_fully": int((wl > 0.999).sum()),
                                             "blended": int(((wl > 1e-3) & (wl <= 0.999)).sum()),
                                             "s_on_the_lower_rim_max": round(float(svl.max()), 3),
                                             "lower_rim_end_vs_anchor_crop_px": round(float(np.linalg.norm(pl[-1] - a_xy[0])), 2),
                                             "moved_mm_max": round(float(np.linalg.norm(Yl - Yhl, axis=1).max() * H_MM), 3)}
        rec[n] = r_n
    return rec


def rim_param(rim_rest, pose):
    """The upper rim at rest (inner -> outer) as shrink_tail sees it -> (P, s, N) of the extended front-image
    polyline, and its outer corner point (crop px).
    """
    m0 = gaussian_filter1d(rim_rest, SMOOTH_ROWS, axis=0, mode="nearest")
    m0[0], m0[-1] = rim_rest[0], rim_rest[-1]
    p0, _ = _proj(m0, pose)
    P0, S0, N0 = _extended(p0)
    return P0, S0, N0, p0[-1]


def band_points(Vl, Fb, D, pose, P0, S0, N0, s_list, t_list):
    """The band's material points at the given (s, t) of the rim (front image at rest, located in the band's own
    rest projection: Fb its faces) -> rest 3D (m,3), with D added (m,3).
    """
    pr, _ = _proj(Vl, pose)
    S, T = np.meshgrid(np.asarray(s_list, float), np.asarray(t_list, float), indexing="ij")
    S, T = S.ravel(), T.ravel()
    q, nq = _at(P0, S0, N0, S)
    q = q + T[:, None] * nq
    P, Q = [], []
    for qq in q:
        j, b, _n = _locate2d(qq, pr, Fb)
        P.append((b[:, None] * Vl[Fb[j]]).sum(0))
        Q.append((b[:, None] * (Vl + D)[Fb[j]]).sum(0))
    return np.array(P), np.array(Q)


def rebuild_close(Vl, offs, sel_band, eye_v, pose, U, rims, depth_rest, depth_closed, targets):
    """Rebuild the band's closed targets from the upper rim: every sel_band vertex keeps its (s, t) on
    the rim at rest and goes to (s, t) on the rim at full weight, at the closed head's front-most
    depth + its height over the head at rest; past either corner it keeps its open place. offs
    {target: (n,3)} changed in place. -> a record
    """
    rec = {}
    pr, zr = _proj(Vl, pose)
    allp = [pr]
    for e in rims:
        for k in rims[e]:
            allp.append(_proj(rims[e][k], pose)[0])
    allp = np.concatenate(allp, 0)
    depth_rest = _filled(depth_rest, allp, U)
    depth_closed = {k: _filled(v, allp, U) for k, v in depth_closed.items()}
    hr = zr - _depth_at(depth_rest, pr, U)
    for n, eyes in targets.items():
        if n not in offs:
            continue
        r_n = {}
        for e in eyes:
            if e not in rims or n not in rims[e]:
                continue
            sel = sel_band & (eye_v == e)
            if not sel.any():
                continue
            m0 = gaussian_filter1d(rims[e]["rest"], SMOOTH_ROWS, axis=0, mode="nearest")
            m1 = gaussian_filter1d(rims[e][n], SMOOTH_ROWS, axis=0, mode="nearest")
            m0[0], m0[-1] = rims[e]["rest"][0], rims[e]["rest"][-1]
            m1[0], m1[-1] = rims[e][n][0], rims[e][n][-1]
            p0, _ = _proj(m0, pose)
            p1, _ = _proj(m1, pose)
            P0, S0, N0 = _extended(p0)
            P1, S1, N1 = _extended(p1, chord=CLOSED_CHORD, squeeze=CLOSED_SQUEEZE)
            sv, tv = _nearest_param(pr[sel], P0, S0, N0)
            q, nq = _at(P1, S1, N1, sv)
            xy1 = q + tv[:, None] * nq
            z1 = _depth_at(depth_closed[n], xy1, U) + np.maximum(hr[sel], 0.3 / H_MM)
            X1 = _unproj(xy1, z1, pose)
            Dm = X1 - Vl[sel]
            if CORNER_BLEND > 0:
                u_out = np.clip((1.0 - sv) / CORNER_BLEND, 0.0, 1.0)
                u_in = np.clip(sv / CORNER_BLEND, 0.0, 1.0)
                w_ = (u_out * u_out * (3 - 2 * u_out)) * (u_in * u_in * (3 - 2 * u_in))
                Dm = w_[:, None] * Dm + (1.0 - w_)[:, None] * offs[n][sel] * KEEP_OLD_PAST_CORNER
            offs[n][sel] = Dm
            r_n[e] = {"vertices": int(sel.sum()), "s_min_max": [round(float(sv.min()), 3), round(float(sv.max()), 3)],
                      "t_crop_px_min_max": [round(float(tv.min()), 2), round(float(tv.max()), 2)],
                      "open_margin_vs_closing_line_length": round(float(np.linalg.norm(np.diff(p0, axis=0), axis=1).sum()
                                                                        / max(np.linalg.norm(np.diff(p1, axis=0), axis=1).sum(), 1e-9)), 3)}
        rec[n] = r_n
    return rec
