"""Eye-opening lines for the automatic annotation: the upper and lower lid lines of an eye traced in the image,
guided by the 28-point anime landmarks.

The corners are the 28-point outer / inner points moved by calibrated offsets (eye-width units); each lid line
is a dynamic-programming path between them in a rectified strip: the upper one on the top edge of the dark
lid-margin band, the lower one on the strongest edge a little above the 28-point lower-lid points.
EYE_DP_VERSION selects the tracer (v3 by default, or v2); eye_all also returns the double-eyelid crease.

Usage: upper, lower, outer, inner = eye_lines(gray, k28, side)   (lines run outer -> inner, image px)
"""
import os
import cv2
import numpy as np

EYE_DP_VERSION = os.environ.get('EYE_DP_VERSION', 'v3')

OUTER_DU, OUTER_DN = -0.075, 0.013
INNER_DU, INNER_DN = 0.041, -0.078
LOWER_UP = 0.035


def frame(p_out, p_in):
    u = (p_in - p_out) / np.linalg.norm(p_in - p_out)
    n = np.array([u[1], -u[0]])
    if n[1] > 0:
        n = -n
    return u, n


def guides(k, side):
    """28-point guides of one eye: outer, upper and inner points and the three lower-lid points;
    side 'L' is the picture-left eye.
    """
    e = {'L': k[11:17], 'R': k[17:23]}
    if k[11:17, 0].mean() > k[17:23, 0].mean():
        e = {'L': k[17:23], 'R': k[11:17]}
    g = e[side]
    mid = 0.5 * (k[11:17, 0].mean() + k[17:23, 0].mean())
    a, b = g[0], g[2]
    inner, outer = (a, b) if abs(a[0] - mid) < abs(b[0] - mid) else (b, a)
    return outer, g[1], inner, g[3:6]


def corners(k, side):
    outer, _, inner, _ = guides(k, side)
    w = np.linalg.norm(inner - outer)
    u, n = frame(outer, inner)
    p_out = outer + w * (OUTER_DU * u + OUTER_DN * n)
    p_in = inner + w * (INNER_DU * u + INNER_DN * n)
    return p_out, p_in


def dp(cost, s0_idx, s1_idx, max_step=3, smooth=0.02):
    """Min-cost path s(t) over the columns of cost (ns, nt) with pinned ends s0_idx and s1_idx; a move of d rows
    between columns costs smooth * d^2, |d| <= max_step.
    """
    ns, nt = cost.shape
    acc = np.full(ns, np.inf)
    acc[s0_idx] = cost[s0_idx, 0]
    back = np.zeros((ns, nt), np.int32)
    idx = np.arange(ns)
    for t in range(1, nt):
        best = np.full(ns, np.inf)
        arg = np.zeros(ns, np.int32)
        for d in range(-max_step, max_step + 1):
            src = idx - d
            ok = (src >= 0) & (src < ns)
            val = np.full(ns, np.inf)
            val[ok] = acc[src[ok]] + smooth * d * d
            m = val < best
            best[m] = val[m]
            arg[m] = src[m]
        acc = best + cost[:, t]
        back[:, t] = arg
    path = np.zeros(nt, np.int32)
    path[-1] = s1_idx
    for t in range(nt - 1, 0, -1):
        path[t - 1] = back[path[t], t]
    return path


def strip(gray, p_out, p_in, s_lo, s_hi, step=0.25):
    u, n = frame(p_out, p_in)
    w = np.linalg.norm(p_in - p_out)
    nt = max(20, int(round(w / step)))
    ts = np.linspace(0, 1, nt)
    ss = np.arange(s_lo, s_hi + 1e-9, step)
    P = p_out[None, None] + (ts[None, :, None] * w) * u[None, None] + ss[:, None, None] * n[None, None]
    vals = cv2.remap(gray, P[..., 0].astype(np.float32), P[..., 1].astype(np.float32), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)
    return ts, ss, vals, u, n, w


def arc(ts, t_m, s_m):
    t_m = float(np.clip(t_m, 0.2, 0.8))
    c = s_m / (t_m * (1 - t_m))
    return c * ts * (1 - ts)


def eye_lines(gray, k, side, blur=0.7):
    """Upper and lower lid lines (outer -> inner, N x 2 each) and the two corners of one eye, in image pixels."""
    r = eye_all(gray, k, side, blur)
    return r['upper'], r['lower'], r['outer'], r['inner']


CREASE_T = (0.12, 0.92)
CREASE_O = (0.06, 0.40)
CREASE_MIN = 6.0
CREASE_RMS = 0.04
INNER_DN_SEARCH = (-0.11, -0.09, -0.07, -0.05, -0.03, -0.01)
OUTER_DU_SEARCH = (-0.13, -0.10, -0.07, -0.04, -0.01)


def remove_catchlights(gray, p_out, p_in):
    """Inpaint small, very bright blobs around the eye (specular catchlights), so that the lid tracing does not
    take the lower edge of a catchlight for the top edge of the lid band. Returns the grey image.
    """
    w = float(np.linalg.norm(p_in - p_out))
    c = 0.5 * (p_out + p_in)
    x0, x1 = int(max(0, min(p_out[0], p_in[0]) - 0.2 * w)), int(min(gray.shape[1], max(p_out[0], p_in[0]) + 0.2 * w))
    y0, y1 = int(max(0, c[1] - 0.45 * w)), int(min(gray.shape[0], c[1] + 0.35 * w))
    sub = np.clip(gray[y0:y1, x0:x1], 0, 255).astype(np.uint8)
    thr = max(np.percentile(sub, 99.0), np.median(sub) + 25)
    m = (sub > thr).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    keep = np.zeros_like(m)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] < 0.012 * w * w:
            keep[lab == i] = 1
    if keep.any():
        keep = cv2.dilate(keep, np.ones((3, 3), np.uint8))
        out = gray.copy()
        out[y0:y1, x0:x1] = cv2.inpaint(sub, keep, 3, cv2.INPAINT_TELEA).astype(np.float32)
        return out
    return gray


def trace(g, p_out, p_in, up_g, low_g, s_hi=0.80):
    """Upper / lower lid DP between the pinned corners in the rectified strip; returns a dict with the two paths,
    the strip and the score (the paths' mean cost per column).
    """
    w0 = np.linalg.norm(p_in - p_out)
    ts, ss, V, u, n, w = strip(g, p_out, p_in, -0.32 * w0, s_hi * w0)
    step = ss[1] - ss[0]
    d = max(1, int(round(1.0 / step)))
    G = np.zeros_like(V)
    G[d:-d] = V[2 * d:] - V[:-2 * d]
    kb = max(2, int(round(2.5 / step)))
    cs = np.cumsum(np.vstack([np.zeros((1, V.shape[1])), V]), axis=0)
    below = np.full_like(V, np.median(V))
    j = np.arange(kb + 1, V.shape[0])
    below[j] = (cs[j - 1] - cs[j - 1 - kb]) / kb
    dark = np.median(V) - below

    def proj(p):
        q = p - p_out
        return float(q @ u) / w, float(q @ n)
    s0 = int(np.argmin(np.abs(ss)))
    tm, sm = proj(up_g)
    prior = arc(ts, tm, sm)
    sig = 0.10 * w
    scale = max(1e-3, np.percentile(np.abs(G), 97))
    dscale = max(1e-3, np.percentile(np.abs(dark), 97))
    cu = -np.clip(G / scale, -1, 1) - 0.7 * np.clip(dark / dscale, -1, 1) + ((ss[:, None] - prior[None]) / sig) ** 2
    cu[ss < 0.0] += 5.0
    pu = dp(cu, s0, s0)
    tl = np.array([proj(p) for p in low_g])
    A = (tl[:, 0] * (1 - tl[:, 0]))
    c = float(A @ tl[:, 1] / max(1e-6, A @ A)) + LOWER_UP * w / 0.25
    priorl = np.minimum(c * ts * (1 - ts), 0.0)
    sigl = 0.06 * w
    cl = -np.clip(np.abs(G) / scale, 0, 1) + ((ss[:, None] - priorl[None]) / sigl) ** 2
    cl[ss > 0.0] += 5.0
    pl = dp(cl, s0, s0)
    cols = np.arange(len(ts))
    score = float(cu[pu, cols].mean() + cl[pl, cols].mean())
    return dict(ts=ts, ss=ss, V=V, u=u, n=n, w=w, pu=pu, pl=pl, score=score, p_out=p_out, p_in=p_in)


def eye_all(gray, k, side, blur=0.7, search=False, version=None):
    """Upper / lower lid lines, corners and double-eyelid crease (None if no clear one) of one eye, as a dict
    (upper, lower, outer, inner, crease, crease_score, crease_rms, eye_w); `version` or EYE_DP_VERSION picks
    the tracer (v3, otherwise v2).
    """
    ver = version or os.environ.get('EYE_DP_VERSION', EYE_DP_VERSION)
    if ver == 'v3':
        return eye_all_v3(gray, k, side, blur=blur, search=search)
    return eye_all_v2(gray, k, side, blur=blur, search=search)


def eye_all_v2(gray, k, side, blur=0.7, search=False):
    """The v2 tracer of eye_all: lid lines by trace() after remove_catchlights (search=True tries a grid of
    corner candidates and keeps the lowest score), smoothed by a running median, and the crease as a dark
    valley above the upper line. Returns eye_all's dict.
    """
    outer_g, up_g, inner_g, low_g = guides(k, side)
    p_out0, p_in0 = corners(k, side)
    g0 = cv2.GaussianBlur(gray, (0, 0), blur)
    g = cv2.GaussianBlur(remove_catchlights(gray, p_out0, p_in0), (0, 0), blur)
    wg = np.linalg.norm(inner_g - outer_g)
    ug, ng = frame(outer_g, inner_g)
    cands = []
    if search:
        for dn in INNER_DN_SEARCH:
            for du in OUTER_DU_SEARCH:
                cands.append((outer_g + wg * (du * ug + OUTER_DN * ng), inner_g + wg * (INNER_DU * ug + dn * ng)))
    else:
        cands.append((p_out0, p_in0))
    best = min((trace(g, po, pi, up_g, low_g) for po, pi in cands), key=lambda r: r['score'])
    ts, ss, u, n, w, pu, pl = (best[x] for x in ('ts', 'ss', 'u', 'n', 'w', 'pu', 'pl'))
    p_out, p_in = best['p_out'], best['p_in']
    step = ss[1] - ss[0]

    def back(path, win):
        S = ss[path].astype(float)
        h = max(1, int(round(win * len(ts) / 2)))
        Sm = S.copy()
        for i in range(h, len(S) - h):
            Sm[i] = np.median(S[i - h:i + h + 1])
        return p_out[None] + (ts[:, None] * w) * u[None] + Sm[:, None] * n[None]

    _, ss0, V0, _, _, _ = strip(g0, p_out, p_in, ss[0], ss[-1])
    m = min(len(ss), len(ss0))
    V0 = V0[:m]
    d2 = max(1, int(round(1.5 / step)))
    Vv = np.zeros_like(V0)
    Vv[d2:-d2] = 0.5 * (V0[2 * d2:] + V0[:-2 * d2]) - V0[d2:-d2]
    cols = np.nonzero((ts >= CREASE_T[0]) & (ts <= CREASE_T[1]))[0]
    offs = np.arange(CREASE_O[0] * w, CREASE_O[1] * w, step)
    s_up = ss[pu]
    idx = (s_up[cols][None, :] + offs[:, None] - ss[0]) / step
    valid = (idx >= 0) & (idx <= m - 1)
    i0 = np.clip(np.floor(idx).astype(int), 0, m - 2)
    fr = np.clip(idx - i0, 0, 1)
    val = (1 - fr) * Vv[i0, cols[None, :]] + fr * Vv[i0 + 1, cols[None, :]]
    val = np.where(valid, val, -5.0)
    vs = max(1e-3, np.percentile(np.abs(Vv[:, cols]), 97))
    cc = -np.clip(val / vs, -1, 1)
    ns_, nt_ = cc.shape
    acc = cc[:, 0].copy()
    bk = np.zeros((ns_, nt_), np.int32)
    ii = np.arange(ns_)
    for t in range(1, nt_):
        bst = np.full(ns_, np.inf)
        arg = np.zeros(ns_, np.int32)
        for dd in (-1, 0, 1):
            src = ii - dd
            ok = (src >= 0) & (src < ns_)
            v = np.full(ns_, np.inf)
            v[ok] = acc[src[ok]] + 0.3 * dd * dd
            mm = v < bst
            bst[mm] = v[mm]
            arg[mm] = src[mm]
        acc = bst + cc[:, t]
        bk[:, t] = arg
    pc = np.zeros(nt_, np.int32)
    pc[-1] = int(np.argmin(acc))
    for t in range(nt_ - 1, 0, -1):
        pc[t - 1] = bk[pc[t], t]
    depth = val[pc, np.arange(nt_)]
    score = float(np.mean(depth))
    o = offs[pc]
    tt = ts[cols]
    cf = np.polyfit(tt, o, 2)
    rms = float(np.sqrt(np.mean((np.polyval(cf, tt) - o) ** 2)) / w)
    crease = None
    if score >= CREASE_MIN and rms <= CREASE_RMS:
        sel = np.linspace(0, len(cols) - 1, 14).round().astype(int)
        sc = s_up[cols][sel] + np.polyval(cf, tt[sel])
        crease = p_out[None] + (tt[sel][:, None] * w) * u[None] + sc[:, None] * n[None]
    return {'upper': back(pu, 0.25), 'lower': back(pl, 0.08), 'outer': p_out, 'inner': p_in, 'crease': crease,
            'crease_score': score, 'crease_rms': rms, 'eye_w': float(w)}


def remove_catchlights_v3(gray, p_out, p_in):
    """Catchlight suppression of the v3 tracer: detect bright blobs bordered by dark pixels inside the eye
    (specular highlights in the iris / pupil) and fill them with the dark half of their border ring; bright
    sclera and upper-eyelid skin stay untouched. Returns the grey image.
    """
    w = float(np.linalg.norm(p_in - p_out))
    u, n = frame(p_out, p_in)
    ts_s, ss_s, V_s, _, _, _ = strip(gray, p_out, p_in, 0.35 * w, 0.65 * w, step=0.5)
    t_mid = (ts_s >= 0.15) & (ts_s <= 0.85)
    skin_med = float(np.percentile(V_s[:, t_mid], 65)) if t_mid.any() else float(np.median(V_s))

    c = 0.5 * (p_out + p_in)
    x0 = int(max(0, min(p_out[0], p_in[0]) - 0.18 * w))
    x1 = int(min(gray.shape[1], max(p_out[0], p_in[0]) + 0.18 * w))
    y0 = int(max(0, c[1] - 0.48 * w))
    y1 = int(min(gray.shape[0], c[1] + 0.42 * w))
    if x1 <= x0 + 4 or y1 <= y0 + 4:
        return gray
    sub = np.clip(gray[y0:y1, x0:x1], 0, 255).astype(np.float32)

    yy, xx = np.mgrid[y0:y1, x0:x1]
    qx = xx - p_out[0]
    qy = yy - p_out[1]
    t_grid = (qx * u[0] + qy * u[1]) / max(1e-6, w)
    s_grid = (qx * n[0] + qy * n[1]) / max(1e-6, w)
    in_eye = (t_grid >= 0.10) & (t_grid <= 0.90) & (s_grid >= -0.34) & (s_grid <= 0.44)

    k_open = max(5, int(round(0.28 * w)) | 1)
    kern_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_open, k_open))
    tophat = sub - cv2.morphologyEx(sub, cv2.MORPH_OPEN, kern_open)
    thr_abs = max(float(np.percentile(sub, 95.5)), float(np.median(sub)) + 25.0)
    cand = (((sub > thr_abs) | (tophat > 30.0)) & in_eye).astype(np.uint8)

    n_cc, lab, st, _ = cv2.connectedComponentsWithStats(cand, 8)
    out = gray.copy()
    sub_out = sub.copy()
    changed = False
    ring_k = max(5, int(round(0.08 * w)) | 1)
    kern_ring = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ring_k, ring_k))
    kern_3 = np.ones((3, 3), np.uint8)
    for i in range(1, n_cc):
        area = st[i, cv2.CC_STAT_AREA]
        if area < 2 or area > 0.075 * w * w:
            continue
        comp = (lab == i).astype(np.uint8)
        dil = cv2.dilate(comp, kern_ring)
        ring = (dil > 0) & (comp == 0)
        if not ring.any():
            continue
        rv = sub[ring]
        bv = sub[comp > 0]
        ring_p25 = float(np.percentile(rv, 25))
        blob_hi = float(np.percentile(bv, 85))
        if ring_p25 < skin_med - 15.0 and (blob_hi - ring_p25) > 30.0:
            dark_ring = rv[rv <= np.percentile(rv, 45)]
            fill_val = float(np.median(dark_ring)) if dark_ring.size else ring_p25
            mask_fill = cv2.dilate(comp, kern_3) > 0
            sub_out[mask_fill] = fill_val
            changed = True
    if changed:
        out[y0:y1, x0:x1] = sub_out
    return out


def concave_envelope(ts, S, sign=1):
    """Upper concave hull (sign=+1) or lower convex hull (sign=-1) of (ts, S) with pinned zero endpoints, so that
    an open eyelid arch cannot dip inward into an iris specular catchlight.
    """
    y = sign * np.asarray(S, dtype=np.float64)
    y[0] = 0.0
    y[-1] = 0.0
    hull = []
    for i in range(len(ts)):
        t_i, y_i = float(ts[i]), float(y[i])
        while len(hull) >= 2:
            _, t1, y1 = hull[-2]
            _, t2, y2 = hull[-1]
            if (t2 - t1) * (y_i - y1) - (y2 - y1) * (t_i - t1) >= 0.0:
                hull.pop()
            else:
                break
        hull.append((i, t_i, y_i))
    ht = np.array([p[1] for p in hull])
    hy = np.array([p[2] for p in hull])
    return sign * np.interp(ts, ht, hy)


def smooth_offsets_v3(S, win_frac, gauss_frac, sign=1, ts=None, env_blend=0.0):
    """Endpoint-pinned smoothing of the offsets S over the whole line: a boundary-tapered running median against
    spikes, an optional blend with the concave-arch envelope across catchlight dips, then an odd-reflection
    Gaussian. The result is clamped to the side given by `sign`.
    """
    S = np.asarray(S, dtype=np.float64).copy()
    n = len(S)
    S[0] = 0.0
    S[-1] = 0.0
    h_max = max(1, int(round(win_frac * n / 2.0)))
    Sm = S.copy()
    for i in range(1, n - 1):
        hi = min(h_max, i, n - 1 - i)
        if hi >= 1:
            Sm[i] = float(np.median(S[i - hi:i + hi + 1]))
    if ts is not None and env_blend > 0.0:
        env = concave_envelope(ts, Sm, sign=sign)
        w_env = env_blend * np.clip(np.minimum(ts / 0.12, (1.0 - ts) / 0.12), 0.0, 1.0)
        Sm = (1.0 - w_env) * Sm + w_env * env
    sigma = max(0.8, gauss_frac * n)
    rad = max(2, int(round(3.0 * sigma)))
    x = np.arange(-rad, rad + 1, dtype=np.float64)
    g = np.exp(-0.5 * (x / sigma) ** 2)
    g /= g.sum()
    pad_l = -Sm[1:rad + 1][::-1] if rad < n else np.zeros(rad)
    pad_r = -Sm[-rad - 1:-1][::-1] if rad < n else np.zeros(rad)
    ext = np.concatenate([pad_l, Sm, pad_r])
    Sg = np.convolve(ext, g, mode='valid')
    Sg[0] = 0.0
    Sg[-1] = 0.0
    if sign > 0:
        Sg = np.maximum(Sg, 0.0)
    elif sign < 0:
        Sg = np.minimum(Sg, 0.0)
    return Sg


def trace_v3(g, p_out, p_in, up_g, low_g, s_hi=0.85):
    """Upper / lower lid DP of the v3 tracer between the pinned corners: as trace(), with a penalty where the
    pixels just above are darker than the upper-lid skin, a rounded arch prior whose variance tapers toward
    the corners, stronger DP smoothness, and LOWER_UP tapered on tall eyes. Returns trace()'s dict + skin_v.
    """
    w0 = np.linalg.norm(p_in - p_out)
    ts, ss, V, u, n, w = strip(g, p_out, p_in, -0.35 * w0, s_hi * w0)
    step = ss[1] - ss[0]
    d = max(1, int(round(1.0 / step)))
    G = np.zeros_like(V)
    G[d:-d] = V[2 * d:] - V[:-2 * d]
    kb = max(2, int(round(2.5 / step)))
    ka = max(2, int(round(2.0 / step)))
    cs = np.cumsum(np.vstack([np.zeros((1, V.shape[1])), V]), axis=0)
    below = np.full_like(V, np.median(V))
    j = np.arange(kb + 1, V.shape[0])
    below[j] = (cs[j - 1] - cs[j - 1 - kb]) / kb
    above = np.full_like(V, np.median(V))
    ja = np.arange(0, V.shape[0] - ka - 1)
    above[ja] = (cs[ja + 1 + ka] - cs[ja + 1]) / ka

    skin_rows = (ss >= 0.38 * w) & (ss <= 0.68 * w)
    t_mid = (ts >= 0.15) & (ts <= 0.85)
    skin_v = float(np.percentile(V[np.ix_(skin_rows, t_mid)], 65)) if (skin_rows.any() and t_mid.any()) else float(np.median(V))
    dark = skin_v - below
    above_dark_pen = np.clip((skin_v - 16.0 - above) / max(18.0, 0.30 * skin_v), 0.0, 2.5) ** 2

    def proj(p):
        q = p - p_out
        return float(q @ u) / w, float(q @ n)

    s0 = int(np.argmin(np.abs(ss)))
    tm, sm = proj(up_g)
    arch_p = np.maximum(0.0, 4.0 * ts * (1.0 - ts))
    tm_c = float(np.clip(tm, 0.25, 0.75))
    u_warp = np.where(ts <= tm_c, 0.5 * ts / tm_c, 0.5 + 0.5 * (ts - tm_c) / (1.0 - tm_c))
    prior = sm * (np.maximum(0.0, 4.0 * u_warp * (1.0 - u_warp)) ** 0.65)
    sig_u = (0.032 + 0.088 * (arch_p ** 0.5)) * w
    scale = max(1e-3, np.percentile(np.abs(G), 97))
    dscale = max(1e-3, np.percentile(np.abs(dark), 97))
    cu = (-np.clip(G / scale, -1, 1)
          - 0.65 * np.clip(dark / dscale, -1, 1)
          + 0.35 * above_dark_pen
          + ((ss[:, None] - prior[None]) / sig_u[None]) ** 2)
    cu[ss < 0.0] += 5.0
    pu = dp(cu, s0, s0, max_step=2, smooth=0.22)

    tl = np.array([proj(p) for p in low_g])
    A = (tl[:, 0] * (1 - tl[:, 0]))
    eff_lower_up = LOWER_UP * float(np.clip((0.40 - sm / w) / 0.14, 0.0, 1.0))
    c = float(A @ tl[:, 1] / max(1e-6, A @ A)) + eff_lower_up * w / 0.25
    priorl = np.minimum(c * ts * (1 - ts), 0.0)
    sig_l = (0.022 + 0.048 * (arch_p ** 0.5)) * w
    cl = -np.clip(np.abs(G) / scale, 0, 1) + ((ss[:, None] - priorl[None]) / sig_l[None]) ** 2
    cl[ss > 0.0] += 5.0
    pl = dp(cl, s0, s0, max_step=2, smooth=0.28)

    cols = np.arange(len(ts))
    score = float(cu[pu, cols].mean() + cl[pl, cols].mean())
    return dict(ts=ts, ss=ss, V=V, u=u, n=n, w=w, pu=pu, pl=pl, score=score, p_out=p_out, p_in=p_in, skin_v=skin_v)


def eye_all_v3(gray, k, side, blur=0.7, search=False):
    """The v3 tracer of eye_all: lid lines by trace_v3() after remove_catchlights_v3 (search=True tries a grid of
    corner candidates), smoothed by smooth_offsets_v3, and the double-eyelid crease as a dark valley above the
    smoothed upper line, outside the dark lash band. Returns eye_all's dict.
    """
    outer_g, up_g, inner_g, low_g = guides(k, side)
    p_out0, p_in0 = corners(k, side)
    g0 = cv2.GaussianBlur(gray, (0, 0), blur)
    g = cv2.GaussianBlur(remove_catchlights_v3(gray, p_out0, p_in0), (0, 0), blur)
    wg = np.linalg.norm(inner_g - outer_g)
    ug, ng = frame(outer_g, inner_g)
    cands = []
    if search:
        for dn in INNER_DN_SEARCH:
            for du in OUTER_DU_SEARCH:
                cands.append((outer_g + wg * (du * ug + OUTER_DN * ng), inner_g + wg * (INNER_DU * ug + dn * ng)))
    else:
        cands.append((p_out0, p_in0))
    best = min((trace_v3(g, po, pi, up_g, low_g) for po, pi in cands), key=lambda r: r['score'])
    ts, ss, u, n, w, pu, pl = (best[x] for x in ('ts', 'ss', 'u', 'n', 'w', 'pu', 'pl'))
    p_out, p_in = best['p_out'], best['p_in']
    step = ss[1] - ss[0]

    Su = smooth_offsets_v3(ss[pu], win_frac=0.14, gauss_frac=0.035, sign=+1, ts=ts, env_blend=0.90)
    Sl = smooth_offsets_v3(ss[pl], win_frac=0.12, gauss_frac=0.035, sign=-1, ts=ts, env_blend=0.50)
    upper = p_out[None] + (ts[:, None] * w) * u[None] + Su[:, None] * n[None]
    lower = p_out[None] + (ts[:, None] * w) * u[None] + Sl[:, None] * n[None]

    _, ss0, V0, _, _, _ = strip(g0, p_out, p_in, ss[0], ss[-1])
    m = min(len(ss), len(ss0))
    V0 = V0[:m]
    skin_v = best['skin_v']
    d2 = max(1, int(round(1.5 / step)))
    Vv = np.zeros_like(V0)
    Vv[d2:-d2] = 0.5 * (V0[2 * d2:] + V0[:-2 * d2]) - V0[d2:-d2]
    cols = np.nonzero((ts >= CREASE_T[0]) & (ts <= CREASE_T[1]))[0]
    offs = np.arange(0.035 * w, CREASE_O[1] * w, step)
    s_up = Su
    idx = (s_up[cols][None, :] + offs[:, None] - ss[0]) / step
    valid = (idx >= 0) & (idx <= m - 1)
    i0 = np.clip(np.floor(idx).astype(int), 0, m - 2)
    fr = np.clip(idx - i0, 0, 1)
    val = (1 - fr) * Vv[i0, cols[None, :]] + fr * Vv[i0 + 1, cols[None, :]]
    lum = (1 - fr) * V0[i0, cols[None, :]] + fr * V0[i0 + 1, cols[None, :]]
    ridge_below = np.maximum.accumulate(lum, axis=0)
    in_lash_band = (lum < skin_v - 70.0) & ((ridge_below - lum) < 4.0)
    val_eff = np.where(valid & (~in_lash_band), val, -5.0)

    vs = max(1e-3, np.percentile(np.abs(Vv[:, cols]), 97))
    cc = -np.clip(val_eff / vs, -1, 1)
    ns_, nt_ = cc.shape
    acc = cc[:, 0].copy()
    bk = np.zeros((ns_, nt_), np.int32)
    ii = np.arange(ns_)
    for t in range(1, nt_):
        bst = np.full(ns_, np.inf)
        arg = np.zeros(ns_, np.int32)
        for dd in (-1, 0, 1):
            src = ii - dd
            ok = (src >= 0) & (src < ns_)
            v = np.full(ns_, np.inf)
            v[ok] = acc[src[ok]] + 0.35 * dd * dd
            mm = v < bst
            bst[mm] = v[mm]
            arg[mm] = src[mm]
        acc = bst + cc[:, t]
        bk[:, t] = arg
    pc = np.zeros(nt_, np.int32)
    pc[-1] = int(np.argmin(acc))
    for t in range(nt_ - 1, 0, -1):
        pc[t - 1] = bk[pc[t], t]
    depth = val_eff[pc, np.arange(nt_)]
    score = float(np.mean(depth))
    o = offs[pc]
    tt = ts[cols]
    cf = np.polyfit(tt, o, 2)
    rms = float(np.sqrt(np.mean((np.polyval(cf, tt) - o) ** 2)) / w)
    crease = None
    if score >= CREASE_MIN and rms <= CREASE_RMS:
        sel = np.linspace(0, len(cols) - 1, 14).round().astype(int)
        sc = s_up[cols][sel] + np.polyval(cf, tt[sel])
        crease = p_out[None] + (tt[sel][:, None] * w) * u[None] + sc[:, None] * n[None]
    return {'upper': upper, 'lower': lower, 'outer': p_out, 'inner': p_in, 'crease': crease,
            'crease_score': score, 'crease_rms': rms, 'eye_w': float(w)}


def calibrate(k, approved):
    """Offsets of the corners in `approved` from the 28-point guides, in eye-width units (du along
    the eye, dn up), for both eyes.
    """
    out = {}
    for side in 'LR':
        outer, _, inner, _ = guides(k, side)
        w = np.linalg.norm(inner - outer)
        u, n = frame(outer, inner)
        po, pi = np.asarray(approved[f'eye_outer_{side}']), np.asarray(approved[f'eye_inner_{side}'])
        out[side] = {'outer_du': float((po - outer) @ u / w), 'outer_dn': float((po - outer) @ n / w),
                     'inner_du': float((pi - inner) @ u / w), 'inner_dn': float((pi - inner) @ n / w)}
    return out
