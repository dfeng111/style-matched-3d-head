"""Assemble a fitted head into a whole head (welded skin, ears, neck, eyeballs, lid sleeves) on the whole-head
template of module3_vroid_rig/vroidfit_template_full.py; geometry only.

The face / skull seam is welded and smoothed, the template's ears and neck are carried by the
fitted head and fitted to the drawing, each eye gets an eyeball in its socket's frame, and the
kinks the fit added are relaxed.

Reads: <m3-dir>/<stem>/refined.npz and params.json (the fitted pose)
Writes: <out>/<stem>/asm.npz (V, faces + part id per face, per-part UV faces), asm.json, grey(_smooth).glb
Usage: python module3_vroid_rig/vroidfit_assemble.py --m3-dir <m3> --out <asm> [stems]
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image
from scipy.spatial import cKDTree

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / _d) for _d in ("module1_perception", "module2_vroid_fitter", "module3_vroid_rig", "module4_skin_bake", "evaluation") if str(Path(__file__).resolve().parents[1] / _d) not in sys.path]
import vroidfit_common as vc  # noqa: E402
from m4_eyes import pose_tensors, project_np  # noqa: E402

TF = vc.OUT / "template_full.npz"
PART_ID = {"face": 0, "skull": 0, "ear": 4, "neck": 5, "mouth": 3, "eye": 1, "lid": 6}


def load_full():
    z = np.load(TF, allow_pickle=True)
    T = {k: z[k] for k in z.files}
    T["names"] = [str(n) for n in z["part_names"]]
    return T


def umeyama(src, dst, scale=True):
    """Similarity (s, R, t) minimising |s R src + t - dst|^2; scale=False keeps s = 1."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    X, Y = src - mu_s, dst - mu_d
    U, S, Vt = np.linalg.svd(Y.T @ X / len(src))
    D = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        D[2, 2] = -1
    R = U @ D @ Vt
    s = (S * np.diag(D)).sum() / (X ** 2).sum(1).mean() if scale else 1.0
    return s, R, mu_d - s * R @ mu_s


def idw(P_query, P_src, D_src, k=12, p=2.0):
    d, j = cKDTree(P_src).query(P_query, k=min(k, len(P_src)))
    w = 1.0 / np.maximum(d, 1e-6) ** p
    return (w[..., None] * D_src[j]).sum(1) / w.sum(1, keepdims=True), d[:, 0]


def part_rows(T, p):
    return np.unique(T["rep"][T[f"{p}_l2g"]])


def carry(T, V, rows, anchors, base_rows, sigma):
    """Rows `rows` (template positions in T["V"]) carried by the fitted head: the similarity fitted on `anchors`
    (template -> V), blended near the junction into the inverse-distance displacement of the nearest
    `base_rows`. Returns the positions and the similarity's scale and rotation angle.
    """
    Vt = T["V"].astype(np.float64)
    s, R, t = umeyama(Vt[anchors], V[anchors])
    sim = (s * (R @ Vt[rows].T)).T + t
    D_near, d = idw(Vt[rows], Vt[base_rows], V[base_rows] - Vt[base_rows])
    w = np.exp(-(d / sigma) ** 2)[:, None]
    return w * (Vt[rows] + D_near) + (1 - w) * sim, {"scale": float(s), "rot_deg": float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))}


def drawn_mask(stem, classes):
    p19 = np.asarray(Image.open(vc.M1 / f"{stem}_parse19.png"))
    return np.isin(p19, classes)


def front_mask(V, F, pose, size=(1024, 1024)):
    """Union of the front-facing triangles of F projected into the crop frame, as a boolean mask of `size`."""
    from PIL import ImageDraw
    xy, Vc = project_np(V.astype(np.float32), pose)
    a, b, c = Vc[F[:, 0]], Vc[F[:, 1]], Vc[F[:, 2]]
    nz = np.cross(b - a, c - a)[:, 2]
    im = Image.new("L", size, 0)
    d = ImageDraw.Draw(im)
    for f in F[nz > 0]:
        d.polygon([tuple(xy[i]) for i in f], fill=255)
    return np.asarray(im) > 0


def fit_ears_rotate(T, V, rows_side, base_rows, pose, stem, rec, thetas=(0, 10, 20, 30, 40, 50), scales=(0.9, 1.0, 1.1, 1.2, 1.35, 1.5)):
    """Per ear, against the drawn ear (parse classes 7 / 8): turn the ear forward about a vertical axis through
    its base by theta and scale it about the base by s (the base held), then set its height and vertical
    position from the visible extents; (theta, s) maximise the IoU of the visible ear with the drawn ear.
    """
    ear = drawn_mask(stem, [7, 8])
    Vt = T["V"]
    head_F = np.concatenate([T["rep"][T[f"{p}_l2g"][T[f"{p}_faces"]]] for p in ("face", "skull")])
    ear_F = T["rep"][T["ear_l2g"][T["ear_faces"]]]
    xy_all, _ = project_np(V.astype(np.float32), pose)
    cx = float(np.mean(xy_all[base_rows, 0]))
    scale_px = float(pose["scale"])
    head_m = front_mask(V, head_F, pose)
    H, W = ear.shape
    xx = np.arange(W)[None, :]
    for side, rows in rows_side.items():
        drawn = ear & ((xx < cx) if side == -1 else (xx > cx))
        if drawn.sum() < 200:
            rec[f"ear_{side}"] = "no drawn ear"
            continue
        ys_d = np.nonzero(drawn)[0]
        d0, d1 = np.percentile(ys_d, 1), np.percentile(ys_d, 99)
        dist_base, _ = cKDTree(Vt[base_rows]).query(Vt[rows])
        w = np.clip(dist_base / 0.05, 0, 1)[:, None]
        base_pt = V[rows[np.argsort(dist_base)[:12]]].mean(0)
        side_F = ear_F[np.sign(Vt[ear_F].mean(1)[:, 0]) == side]
        P0 = V[rows].copy()
        best = (-1.0, None, None)
        for th in thetas:
            phi = -side * np.radians(th)
            c, s_ = np.cos(phi), np.sin(phi)
            Ry = np.array([[c, 0, s_], [0, 1, 0], [-s_, 0, c]])
            for sc in scales:
                P = base_pt + ((P0 - base_pt) @ Ry.T) * sc
                P = P0 + w * (P - P0)
                Vt_ = V.copy()
                Vt_[rows] = P
                vis = front_mask(Vt_, side_F, pose) & ~head_m
                eys = np.nonzero(vis)[0]
                if len(eys) < 50:
                    continue
                m0, m1 = np.percentile(eys, 1), np.percentile(eys, 99)
                sy = float(np.clip((d1 - d0) / max(1.0, m1 - m0), 0.75, 1.6))
                dy = float(0.5 * (d0 + d1) - 0.5 * (m0 + m1))
                cyc = 0.5 * (P[:, 1].max() + P[:, 1].min())
                P2 = P.copy()
                P2[:, 1] = cyc + (P[:, 1] - cyc) * (1 + (sy - 1) * w[:, 0]) - (dy / scale_px) * w[:, 0]
                Vt_[rows] = P2
                vis = front_mask(Vt_, side_F, pose) & ~head_m
                iou = float((vis & drawn).sum() / max(1, (vis | drawn).sum()))
                if iou > best[0]:
                    best = (iou, P2, {"theta_deg": th, "scale": sc, "vertical_scale": round(sy, 3), "shift_px": round(dy, 1)})
        if best[1] is not None:
            V[rows] = best[1]
            rec[f"ear_{side}"] = {**best[2], "iou": round(best[0], 3)}
    return V


EAR_MODE, EAR_RAMP = "aniso", 0.05
EAR_FIT = False
EAR_CONTOUR_FIT = True
ROOT_SLIDE = True


def fit_ears(T, V, rows_side, base_rows, pose, stem, rec, iters=3):
    """Per ear, fit the visible part of the projected ear to the drawn ear's outer edge, top and bottom (parse
    classes 7 / 8) by a lateral stretch about the ear's base and a vertical scale + shift, in `iters` passes.
    """
    ear = drawn_mask(stem, [7, 8])
    ys, xs = np.nonzero(ear)
    Vt = T["V"]
    head_F = np.concatenate([T["rep"][T[f"{p}_l2g"][T[f"{p}_faces"]]] for p in ("face", "skull")])
    ear_F = T["rep"][T["ear_l2g"][T["ear_faces"]]]
    xy_all, _ = project_np(V.astype(np.float32), pose)
    cx = float(np.mean(xy_all[base_rows, 0]))
    scale_px = float(pose["scale"])
    for side, rows in rows_side.items():
        sel = (xs < cx) if side == -1 else (xs > cx)
        if sel.sum() < 200:
            rec[f"ear_{side}"] = "no drawn ear"
            continue
        d_out = xs[sel].min() if side == -1 else xs[sel].max()
        d0, d1 = np.percentile(ys[sel], 1), np.percentile(ys[sel], 99)
        dist_base, _ = cKDTree(Vt[base_rows]).query(Vt[rows])
        tt = np.clip(dist_base / EAR_RAMP, 0, 1)
        w = tt if EAR_MODE == "aniso" else tt * tt * (3 - 2 * tt)
        side_F = ear_F[np.sign(Vt[ear_F].mean(1)[:, 0]) == side]
        hist = []
        for _ in range(iters):
            head_m = front_mask(V, head_F, pose)
            ear_m = front_mask(V, side_F, pose) & ~head_m
            eys, exs = np.nonzero(ear_m)
            if len(exs) < 50:
                break
            m_out = exs.min() if side == -1 else exs.max()
            m0, m1 = np.percentile(eys, 1), np.percentile(eys, 99)
            base_pt = V[rows[np.argsort(dist_base)[:12]]].mean(0)
            bx = float(project_np(base_pt[None].astype(np.float32), pose)[0][0, 0])
            sx = float(np.clip((d_out - bx) / (m_out - bx) if abs(m_out - bx) > 2 else 1.0, 0.75, 1.6))
            sy = float(np.clip((d1 - d0) / max(1.0, m1 - m0), 0.75, 1.6))
            dy = float(0.5 * (d0 + d1) - 0.5 * (m0 + m1))
            hist.append({"drawn": [int(d_out), round(float(d0), 1), round(float(d1), 1)], "model": [int(m_out), round(float(m0), 1), round(float(m1), 1)],
                         "sx": round(sx, 3), "sy": round(sy, 3), "dy_px": round(dy, 1)})
            P = V[rows].copy()
            if EAR_MODE == "aniso":
                P[:, 0] = base_pt[0] + (P[:, 0] - base_pt[0]) * (1 + (sx - 1) * w)
                cyc = 0.5 * (P[:, 1].max() + P[:, 1].min())
                P[:, 1] = cyc + (P[:, 1] - cyc) * (1 + (sy - 1) * w) - (dy / scale_px) * w
            else:
                s = float(np.sqrt(sx * sy))
                P = base_pt + (P - base_pt) * (1 + (s - 1) * w[:, None])
                P[:, 1] -= (dy / scale_px) * w
            V[rows] = P
        rec[f"ear_{side}"] = hist
    return V


def fit_neck(T, V, rows, junction_rows, pose, stem, rec):
    """Fit the neck width below the jaw to the drawn neck (parse class 14): per image row the drawn
    width against the projected neck's, giving one lateral scale (x and z) about the neck axis
    that ramps in below the junction.
    """
    neck = drawn_mask(stem, [14])
    if neck.sum() < 500:
        rec["neck"] = "no drawn neck"
        return V
    xy, _ = project_np(V[rows], pose)
    jy = float(project_np(V[junction_rows], pose)[0][:, 1].max())
    ys = np.nonzero(neck.any(1))[0]
    y_lo, y_hi = max(jy + 0.15 * (ys.max() - jy), ys.min()), ys.min() + 0.8 * (ys.max() - ys.min())
    ratios = []
    for y in np.linspace(y_lo, y_hi, 12):
        r = int(round(y))
        xs = np.nonzero(neck[r])[0]
        band = np.abs(xy[:, 1] - y) < 4
        if len(xs) < 5 or band.sum() < 4:
            continue
        ratios.append((xs.max() - xs.min()) / max(1e-3, xy[band, 0].max() - xy[band, 0].min()))
    if not ratios:
        rec["neck"] = "no overlap"
        return V
    k = float(np.clip(np.median(ratios), 0.6, 1.5))
    Vt = T["V"]
    top = Vt[junction_rows, 1].min()
    ramp = np.clip((top - Vt[rows, 1]) / 0.12, 0, 1)
    axis = V[rows][Vt[rows, 1] < top - 0.12].mean(0) if (Vt[rows, 1] < top - 0.12).any() else V[rows].mean(0)
    P = V[rows].copy()
    f = 1 + (k - 1) * ramp
    P[:, 0] = axis[0] + (P[:, 0] - axis[0]) * f
    P[:, 2] = axis[2] + (P[:, 2] - axis[2]) * f
    V[rows] = P
    rec["neck"] = {"width_scale": round(k, 3), "rows_compared": len(ratios)}
    return V


RELAX = {"thr_deg": 15.0, "rings": 2, "rounds": 8, "iters": 10, "lam": 0.5, "zone_rings": 4}


def skin_faces(T):
    """Faces of the visible skin (face + skull + ears + neck) on the welded rows, as asm.npz's parts 0 / 4 / 5."""
    return np.concatenate([T["rep"][T[f"{p}_l2g"][T[f"{p}_faces"]]] for p in ("face", "skull", "ear", "neck")])


def held_rows():
    """Rows the relax never moves (the marked nose tip / base and mouth centre) and the seed rows of the zones it
    stays out of (both eye rims and the mouth seam; RELAX's zone rings are added around them): (held, zone).
    """
    t = np.load(vc.TPL, allow_pickle=True)
    names = [str(n) for n in t["landmark_names"]]
    seam = vc.mouth_seam(t["vertices"], t["faces"], t["face_part"], t["landmark_xyz"][names.index("mouth")])
    held = np.array([vc.TPL_NOSE_TIP, vc.TPL_NOSE_BASE, *vc.TPL_MOUTH_MID], np.int64)
    zone = np.unique(np.concatenate([t["eye_rim_xneg"], t["eye_rim_xpos"], np.asarray(seam).ravel()]).astype(np.int64))
    return held, zone


def rings_from(A, seeds, n_rings, n):
    """Ring distance (0 = seed) over the adjacency A, up to n_rings; 99 beyond."""
    ring = np.full(n, 99)
    front = np.unique(seeds)
    ring[front] = 0
    for k in range(1, n_rings + 1):
        nb = np.unique(A[front].indices)
        nb = nb[ring[nb] > k]
        ring[nb] = k
        front = nb
    return ring


def crease_relax(V, Vref, Fs, held, rec, thr_deg, rings, rounds, iters, lam, h_mm, zone_rows=(), zone_rings=4, key="crease_relax"):
    """Smooth the displacement D = V - Vref (Jacobi) on the rows within `rings` rings of every edge
    of Fs whose dihedral angle exceeds Vref's by > thr_deg; `held` rows and the rows within
    zone_rings rings of zone_rows do not move and seed nothing. Repeated up to `rounds` times
    until no such edge is left; the best round is kept.
    """
    from scipy.sparse import coo_matrix
    from vroidfit_qa_handover import dihedral
    n = len(V)
    E0, a0 = dihedral(Vref, Fs)
    Eu = np.unique(np.sort(np.concatenate([Fs[:, [0, 1]], Fs[:, [1, 2]], Fs[:, [2, 0]]]), 1), axis=0)
    A = coo_matrix((np.ones(2 * len(Eu)), (np.r_[Eu[:, 0], Eu[:, 1]], np.r_[Eu[:, 1], Eu[:, 0]])), shape=(n, n)).tocsr()
    deg = np.maximum(np.asarray(A.sum(1)).ravel(), 1)[:, None]
    zone = rings_from(A, np.asarray(zone_rows, np.int64), zone_rings, n) <= zone_rings if len(zone_rows) else np.zeros(n, bool)
    held = np.union1d(held, np.nonzero(zone)[0])
    V0 = V.copy()
    log = []
    best = None
    for _ in range(rounds + 1):
        E1, a1 = dihedral(V, Fs)
        g = a1 - a0
        out = ~zone[E1].any(1)
        hot = E1[(g > thr_deg) & out]
        score = (int(len(hot)), float(g[out].max()))
        log.append({"edges_over": score[0], "max_growth": round(score[1], 2)})
        if best is None or score < best[0]:
            best = (score, V.copy())
        if not len(hot) or len(log) > rounds:
            break
        ring = rings_from(A, hot.ravel(), rings, n)
        w = np.where(ring <= 1, 1.0, np.where(ring <= rings, 0.5, 0.0))
        w[held] = 0.0
        D = V - Vref
        for _ in range(iters):
            D = D + lam * w[:, None] * ((A @ D) / deg - D)
        V = Vref + D
    V = best[1]
    E1, a1 = dihedral(V, Fs)
    g = a1 - a0
    mv = np.linalg.norm(V - V0, axis=1)
    rec[key] = {**{k: v for k, v in RELAX.items()}, "rounds": log,
                           "kept": {"edges_over_outside_zone": best[0][0], "max_growth_outside_zone": round(best[0][1], 2)},
                           "final_edges_over_all": int((g > thr_deg).sum()), "final_max_growth_all": round(float(g.max()), 2),
                           "rows_moved": int((mv > 1e-6).sum()), "max_move": round(float(mv.max()), 5), "max_move_mm": round(float(mv.max()) * h_mm, 2)}
    return V


LID_SLEEVE = True
LID_SLEEVE_DEPTH = (0.012, None)
LID_SLEEVE_PAST = 0.3
LID_SLEEVE_WIDEN = (1.0, 1.0)

def lid_sleeve(V, loop, ball=None, F_face=None):
    """Two loops behind the rim loop (loop 1 continues the lid wall, loop 2 lies past the eyeball's
    widest section) and the quads rim -> loop 1 -> loop 2, facing the socket's axis. Returns the
    added rows' positions, faces (added rows as 0.., rim rows as -row-1), per-corner UVs, each
    row's rim row and level (1, 2).
    """
    c, u, v, n, loc = socket_frame(V, loop)
    a0, b0 = 0.5 * (loc[:, 0].max() + loc[:, 0].min()), 0.5 * (loc[:, 1].max() + loc[:, 1].min())
    m = len(loop)
    rings = [[-int(r) - 1 for r in loop]]
    P = []
    for k, (dep, wid) in enumerate(zip(LID_SLEEVE_DEPTH, LID_SLEEVE_WIDEN)):
        A = a0 + (loc[:, 0] - a0) * wid
        B = b0 + (loc[:, 1] - b0) * wid
        if k == 0 and F_face is not None:
            rs = set(int(i) for i in loop)
            P1 = np.zeros((m, 3))
            for i_, r_ in enumerate(loop):
                nb_ = np.unique(F_face[(F_face == r_).any(1)])
                nb_ = [int(j_) for j_ in nb_ if int(j_) not in rs]
                wall = V[r_] - V[nb_].mean(0) if nb_ else -n
                wall = wall / max(np.linalg.norm(wall), 1e-12)
                rad = (V[r_] - c) - ((V[r_] - c) @ n) * n
                rad = rad / max(np.linalg.norm(rad), 1e-12)
                lat = wall - (wall @ n) * n
                out_ = max(float(lat @ rad), 0.0)
                back = max(float(-(wall @ n)), 0.6)
                dvec = out_ * rad - back * n
                P1[i_] = V[r_] + dep * dvec / np.linalg.norm(dvec)
            P.append(P1)
            rings.append(list(range(k * m, (k + 1) * m)))
            continue
        if dep is None:
            cz = ball["pole_h"] - ball["az"]
            H = np.minimum(loc[:, 2] - 0.03, cz - LID_SLEEVE_PAST * ball["az"])
        else:
            H = loc[:, 2] - dep
        P.append(c + np.outer(A, u) + np.outer(B, v) + np.outer(H, n))
        rings.append(list(range(k * m, (k + 1) * m)))
    P = np.concatenate(P)
    F, UV = [], []
    for k in range(2):
        r0, r1 = rings[k], rings[k + 1]
        for i in range(m):
            j = (i + 1) % m
            u0, u1 = i / m, (i + 1) / m
            F += [[r0[i], r0[j], r1[j]], [r0[i], r1[j], r1[i]]]
            UV += [[[u0, k / 2], [u1, k / 2], [u1, (k + 1) / 2]], [[u0, k / 2], [u1, (k + 1) / 2], [u0, (k + 1) / 2]]]
    F, UV = np.array(F), np.array(UV, np.float64)
    Pall = lambda idx: np.where((idx >= 0)[..., None], P[np.clip(idx, 0, None)], V[np.clip(-idx - 1, 0, None)])   # noqa: E731
    X0, X1, X2 = Pall(F[:, 0]), Pall(F[:, 1]), Pall(F[:, 2])
    nf = np.cross(X1 - X0, X2 - X0)
    cen = (X0 + X1 + X2) / 3
    to_axis = (c - cen) - np.outer((c - cen) @ n, n)
    if float(np.sum(nf * to_axis)) < 0:
        F = F[:, [0, 2, 1]]
        UV = UV[:, [0, 2, 1]]
    rim_of = np.concatenate([np.asarray(loop), np.asarray(loop)])
    lev = np.concatenate([np.full(m, 1.0), np.full(m, 2.0)])
    return P, F, UV, rim_of, lev


def uv_sphere(n_u=48, n_v=24):
    th = np.linspace(0, np.pi, n_v + 1)
    ph = np.linspace(0, 2 * np.pi, n_u + 1)[:-1]
    P = [np.array([0, 0, -1.0])]
    for t in th[1:-1]:
        for p in ph:
            P.append(np.array([np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), -np.cos(t)]))
    P.append(np.array([0, 0, 1.0]))
    P = np.array(P)
    F = []
    for j in range(n_u):
        F.append([0, 1 + (j + 1) % n_u, 1 + j])
    for i in range(n_v - 2):
        for j in range(n_u):
            a, b = 1 + i * n_u + j, 1 + i * n_u + (j + 1) % n_u
            c, d = a + n_u, b + n_u
            F += [[a, b, d], [a, d, c]]
    last = len(P) - 1
    base = 1 + (n_v - 2) * n_u
    for j in range(n_u):
        F.append([base + j, base + (j + 1) % n_u, last])
    return P, np.array(F)


def socket_frame(V, loop):
    R = V[loop]
    c = R.mean(0)
    X = R - c
    _, vec = np.linalg.eigh(X.T @ X)
    n = vec[:, 0]
    if n[2] < 0:
        n = -n
    u = np.array([1.0, 0, 0]) - n[0] * n
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    loc = np.stack([X @ u, X @ v, X @ n], 1)
    return c, u, v, n, loc


def eyeball(V, loop, margin=0.006):
    """Flattened ellipsoid behind the fitted rim: semi-axes (1.15 hw, 1.2 hh, 0.45 hw) in the socket frame, its
    surface `margin` behind every rim vertex. UVs: the front projection (a, b) / (2 ax, 2 ay) + 0.5.
    """
    c, u, v, n, loc = socket_frame(V, loop)
    a0, b0 = 0.5 * (loc[:, 0].max() + loc[:, 0].min()), 0.5 * (loc[:, 1].max() + loc[:, 1].min())
    hw, hh = 0.5 * (loc[:, 0].max() - loc[:, 0].min()), 0.5 * (loc[:, 1].max() - loc[:, 1].min())
    ax, ay, az = 1.15 * hw, 1.2 * hh, 0.45 * hw
    cap = az * np.sqrt(np.clip(1 - ((loc[:, 0] - a0) / ax) ** 2 - ((loc[:, 1] - b0) / ay) ** 2, 0, None))
    cz = float(np.min(loc[:, 2] - margin - cap))
    S, F = uv_sphere()
    A, B, Hh = a0 + S[:, 0] * ax, b0 + S[:, 1] * ay, cz + S[:, 2] * az
    P = c + np.outer(A, u) + np.outer(B, v) + np.outer(Hh, n)
    uv = np.stack([0.5 + 0.5 * S[:, 0], 0.5 + 0.5 * S[:, 1]], 1)
    return P, F, uv, {"ax": float(ax), "ay": float(ay), "az": float(az), "pole_h": float(cz + az)}


def assemble(stem, m3_dir, T, tpl_rims, template_only=False, vref=None):
    """Assemble one head: weld and smooth the face / skull seam, carry the ears and neck and fit them to the
    drawing, relax creases against `vref`, add eyeballs and lid sleeves. template_only: the undeformed
    template through the same assembly without the drawing-driven fits. Returns (asm, record, params).
    """
    Vt = T["V"].astype(np.float64)
    nb = int(T["n_base"])
    V = Vt.copy()
    if template_only:
        class _NoFit(dict):
            files = []
        z, params, pose = _NoFit(), None, None
    else:
        z = np.load(Path(m3_dir) / stem / "refined.npz", allow_pickle=True)
        params = json.loads((Path(m3_dir) / stem / "params.json").read_text())
        pose = pose_tensors(params)
        V[:nb] = z["vertices"].astype(np.float64)
    rep = T["rep"]
    rec = {"stem": stem}
    if "offsets" in z.files:
        off = z["offsets"].astype(np.float64)
        skin_rows = np.unique(np.concatenate([T["face_l2g"], T["skull_l2g"]]))
        skin_rows = skin_rows[skin_rows < nb]
        mouth_rows = np.unique(T["mouth_l2g"])
        dd, jj = cKDTree(Vt[skin_rows]).query(Vt[mouth_rows], k=24)
        w = np.exp(-(dd / 0.05) ** 2)
        smooth = (w[..., None] * off[skin_rows][jj]).sum(1) / np.maximum(w.sum(1, keepdims=True), 1e-12)
        V[mouth_rows] = V[mouth_rows] - off[mouth_rows] + smooth
        rec["mouth_offsets_smoothed"] = {"rows": int(len(mouth_rows)), "max_change": round(float(np.linalg.norm(smooth - off[mouth_rows], axis=1).max()), 5)}
    face_rows, skull_rows = part_rows(T, "face"), part_rows(T, "skull")
    wl = np.nonzero((rep != np.arange(len(rep))) & (np.arange(len(rep)) < nb))[0]
    if len(wl):
        corr = V[rep[wl]] - V[wl]
        free = np.setdiff1d(skull_rows, wl)
        dd = np.linalg.norm(Vt[free][:, None] - Vt[wl][None], axis=2)
        w = np.exp(-(dd / 0.05) ** 2)
        V[free] += (w @ corr) / np.maximum(w.sum(1, keepdims=True), 1e-9) * np.exp(-(dd.min(1) / 0.08) ** 2)[:, None]
        V[wl] = V[rep[wl]]
        rec["seam_gap_closed"] = {"rows": int(len(wl)), "mean": round(float(np.linalg.norm(corr, axis=1).mean()), 5), "max": round(float(np.linalg.norm(corr, axis=1).max()), 5)}
    base_skin = np.union1d(face_rows, skull_rows)
    base_skin = base_skin[base_skin < nb]
    if len(wl):
        Fw = np.concatenate([rep[T[f"{p}_l2g"][T[f"{p}_faces"]]] for p in ("face", "skull")])
        E = np.unique(np.sort(np.concatenate([Fw[:, [0, 1]], Fw[:, [1, 2]], Fw[:, [2, 0]]]), 1), axis=0)
        seam_rows = np.unique(rep[wl])
        dseam, _ = cKDTree(Vt[seam_rows]).query(Vt)
        wgt = np.clip(1 - dseam / 0.08, 0, 1)
        wgt[np.isin(np.arange(len(V)), np.unique(Fw), invert=True)] = 0
        deg = np.bincount(E.ravel(), minlength=len(V)).astype(np.float64)
        for k in range(24):
            S = np.zeros_like(V)
            np.add.at(S, E[:, 0], V[E[:, 1]])
            np.add.at(S, E[:, 1], V[E[:, 0]])
            L = S / np.maximum(deg, 1)[:, None] - V
            f = 0.5 if k % 2 == 0 else -0.53
            V = V + (f * wgt)[:, None] * L * (deg > 0)[:, None]
        rec["seam_relax_rows"] = int((wgt > 0).sum())
    ear_rows = part_rows(T, "ear")
    ear_new = ear_rows[ear_rows >= nb]
    ears = {}
    for side in (-1, 1):
        rows = ear_new[np.sign(Vt[ear_new, 0]) == side]
        base_c = Vt[ear_rows[(ear_rows < nb) & (np.sign(Vt[ear_rows, 0]) == side)]].mean(0)
        anchors = base_skin[(np.linalg.norm(Vt[base_skin] - base_c, axis=1) < 0.14) & (np.sign(Vt[base_skin, 0]) == side)]
        V[rows], info = carry(T, V, rows, anchors, base_skin, sigma=0.03)
        rec[f"ear_carry_{side}"] = {**{k: round(v, 4) for k, v in info.items()}, "anchors": int(len(anchors))}
        ears[side] = rows
    if not template_only and EAR_FIT:
        V = fit_ears(T, V, ears, base_skin, pose, stem, rec)
    rec["ear_fit"] = "on" if (EAR_FIT and not template_only) else "off (carried by the head only)"
    neck_rows = part_rows(T, "neck")
    neck_new = neck_rows[neck_rows >= nb]
    junction = neck_rows[neck_rows < nb]
    lower = base_skin[Vt[base_skin, 1] < Vt[junction, 1].max() + 0.12]
    V[neck_new], info = carry(T, V, neck_new, lower, base_skin, sigma=0.05)
    rec["neck_carry"] = {**{k: round(v, 4) for k, v in info.items()}, "anchors": int(len(lower))}
    if not template_only:
        V = fit_neck(T, V, neck_new, junction, pose, stem, rec)
    if not template_only and vref is not None:
        held, zone = held_rows()
        V = crease_relax(V, vref[:len(V)].astype(np.float64), skin_faces(T), held, rec,
                         h_mm=float(T["H_m"]) * 1000, zone_rows=zone, **RELAX)
        if len(wl):
            V[wl] = V[rep[wl]]
        if EAR_CONTOUR_FIT:
            import vroidfit_ears as ve
            base_side = {s: ear_rows[(ear_rows < nb) & (np.sign(Vt[ear_rows, 0]) == s)] for s in (-1, 1)}
            ear_F = rep[T["ear_l2g"][T["ear_faces"]]]
            ear_F_side = {s: ear_F[np.sign(Vt[ear_F].mean(1)[:, 0]) == s] for s in (-1, 1)}
            head_F = np.concatenate([rep[T[f"{p}_l2g"][T[f"{p}_faces"]]] for p in ("face", "skull", "neck")])
            vr_ = vref[:len(V)].astype(np.float64)
            Fsk = skin_faces(T)
            slides = [0.0]
            if ROOT_SLIDE:
                parts_F = {p_: rep[T[f"{p_}_l2g"][T[f"{p_}_faces"]]] for p_ in ("face", "skull", "neck")}
                F_all = np.concatenate(list(parts_F.values()))
                names_all = np.concatenate([np.full(len(f_), p_) for p_, f_ in parts_F.items()])
                tz_ = np.load(vc.TPL, allow_pickle=True)
                setup = ve.slide_setup(T, V, base_side, ears, F_all, names_all, None, pose, stem,
                                       np.concatenate([tz_["eye_rim_xneg"], tz_["eye_rim_xpos"]]))
                slides = list(ve.ROOT_SLIDE_D)
                zone_rows = np.concatenate([S_["zone"] for S_ in setup["sides"].values()])
            from vroidfit_qa_handover import dihedral as _dih
            mov_all = np.concatenate([ears[-1], ears[1]] + ([zone_rows, base_side[-1], base_side[1]] if ROOT_SLIDE else []))
            Fz = Fsk[np.isin(Fsk, mov_all).any(1)]
            _, a0z = _dih(vr_, Fz)
            cands = []
            V_pre = V.copy()
            for d in slides:
                if d > 0:
                    Vd, srec = ve.root_slide(V_pre, d, setup)
                else:
                    Vd, srec = V_pre.copy(), {"d": 0.0}
                ef = ve.EarFit(T, Vd, ears, base_side, head_F, ear_F_side, pose, stem, Vref=vr_, skin_F=Fsk)
                before = ve.summary(ef.distances(V_pre))
                p, f, _ = ef.fit()
                Vf = ef.apply(p)
                summ = ve.summary(ef.distances(Vf))
                _, a1z = _dih(Vf, Fz)
                gz = a1z - a0z
                sel = sum(max(0.0, v_["max_px"] - 6.0) + 2.0 * max(0.0, v_["mean_px"] - 3.0) for v_ in summ["per_side"].values())
                sel += 0.02 * (summ["max_px"] + summ["mean_px"]) + 5.0 * float((gz > 20).sum())
                srec.update({"d_mm": round(d * float(T["H_m"]) * 1000, 2), "ear": summ, "edges_over_20": int((gz > 20).sum()),
                             "edges_over_15": int((gz > 15).sum()), "select_score": round(sel, 3)})
                cands.append((sel, d, Vf, p, f, summ, srec, before))
            ok_c = [c_ for c_ in cands if c_[6]["edges_over_20"] <= cands[0][6]["edges_over_20"]]
            sel, d, V, p, f, summ, srec, before = min(ok_c, key=lambda c_: c_[0])
            rec["ear_root_slide"] = {"chosen_d": d, "chosen_d_mm": round(d * float(T["H_m"]) * 1000, 2),
                                     "candidates": [c_[6] for c_ in cands], "setup": ve.SLIDE if ROOT_SLIDE else None,
                                     "zone_rows": int(len(zone_rows)) if ROOT_SLIDE else 0}
            rec["ear_contour_fit"] = {"s": round(float(p[0]), 4), "theta_deg": round(float(p[1]), 2), "dy": round(float(p[2]), 4), "sl": round(float(p[3]), 4),
                                      "dy_mm": round(float(p[2]) * float(T["H_m"]) * 1000, 2), "score": round(f, 3),
                                      "before": before, "after": summ,
                                      "ear_edges_growth_over_15": {"after": srec["edges_over_15"]}, "ear_edges_growth_over_20": {"after": srec["edges_over_20"]},
                                      "about": "uniform scale about the ear root, flare about the root's hinge line, vertical shift, length along the hinge; "
                                               "the same for both ears (mirrored); weight 0 on the root ring -> 1 at %.2f head heights; "
                                               "the root first slid down along the skull surface by the chosen d (ear_root_slide)" % ve.RAMP}
    faces, pids, uvf, pname = [], [], [], []
    for p in ("face", "skull", "ear", "neck", "mouth"):
        Fl = T[f"{p}_faces"]
        faces.append(rep[T[f"{p}_l2g"][Fl]])
        pids.append(np.full(len(Fl), PART_ID[p]))
        uvf.append(T[f"{p}_uv"][Fl])
        pname += [p] * len(Fl)
    eyes = {}
    for side in (-1, 1):
        loop = vc.ordered_loop(None, tpl_rims[side])
        P, Fe, uve, info = eyeball(V, loop)
        off = len(V)
        V = np.concatenate([V, P])
        faces.append(Fe + off)
        pids.append(np.full(len(Fe), PART_ID["eye"]))
        uvf.append(uve[Fe])
        pname += ["eye_" + ("L" if side == -1 else "R")] * len(Fe)
        eyes[side] = info
    rec["eyeballs"] = {("L" if s == -1 else "R"): {k: round(v, 4) for k, v in i.items()} for s, i in eyes.items()}
    tube_rows, tube_rim, tube_level = [], [], []
    if LID_SLEEVE:
        for side in (-1, 1):
            loop = vc.ordered_loop(None, tpl_rims[side])
            P, Fl, uvl, rim_of, lev = lid_sleeve(V, loop, eyes[side], rep[T["face_l2g"][T["face_faces"]]])
            off = len(V)
            V = np.concatenate([V, P])
            Fl = np.where(Fl >= 0, Fl + off, -Fl - 1)
            faces.append(Fl)
            pids.append(np.full(len(Fl), PART_ID["lid"]))
            uvf.append(uvl)
            pname += ["lid"] * len(Fl)
            tube_rows.append(np.arange(off, off + len(P)))
            tube_rim.append(rim_of)
            tube_level.append(lev)
        rec["lid_sleeve"] = {"depth": [LID_SLEEVE_DEPTH[0], "to the ball's widest section + %.1f x its depth" % LID_SLEEVE_PAST],
                             "rows": int(sum(len(t) for t in tube_rows)), "widen": LID_SLEEVE_WIDEN}
    F = np.concatenate(faces)
    out = {"V": V.astype(np.float32), "F": F.astype(np.int64), "part": np.concatenate(pids).astype(np.int64),
           "uv_faces": np.concatenate(uvf).astype(np.float32), "part_name": np.array(pname)}
    if tube_rows:
        out.update({"tube_rows": np.concatenate(tube_rows).astype(np.int64), "tube_rim": np.concatenate(tube_rim).astype(np.int64),
                    "tube_level": np.concatenate(tube_level).astype(np.float32)})
    return out, rec, params


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stems", nargs="*", default=[vc.stem_of(a) for a in vc.IDS])
    ap.add_argument("--m3-dir", default=None, help="directory of the fitted run (not needed with --template)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--template", action="store_true", help="assemble the undeformed template instead -> <out>/asm.npz")
    ap.add_argument("--no-relax", action="store_true", help="skip the crease relax")
    ap.add_argument("--no-root-slide", action="store_true", help="fit the ears on the unslid root: skip the slide of the ear root down along the "
                                                                 "skull surface")
    args = ap.parse_args()
    global ROOT_SLIDE
    if args.no_root_slide:
        ROOT_SLIDE = False
    T = load_full()
    t = np.load(vc.TPL, allow_pickle=True)
    rims = {-1: np.asarray(t["eye_rim_edges_xneg"]), 1: np.asarray(t["eye_rim_edges_xpos"])}
    vref = None
    if not args.template and not args.no_relax:
        vref = assemble("template", None, T, rims, template_only=True)[0]["V"]
    for stem in (["template"] if args.template else args.stems):
        stem = stem if args.template else vc.stem_of(stem)
        asm, rec, params = assemble(stem, args.m3_dir, T, rims, template_only=args.template, vref=vref)
        d = Path(args.out) if args.template else Path(args.out) / stem
        d.mkdir(parents=True, exist_ok=True)
        np.savez(d / "asm.npz", **asm)
        (d / "asm.json").write_text(json.dumps(rec, indent=1))
        keep = asm["part"] != 3
        m = trimesh.Trimesh(asm["V"], asm["F"][keep], process=False)
        m.remove_unreferenced_vertices()
        m.export(d / "grey.glb")
        from vroidfit_render import subdivide_skin
        V2, F2, P2, _ = subdivide_skin(asm["V"].astype(np.float64), asm["F"], asm["part"])
        m = trimesh.Trimesh(V2, F2[P2 != 3], process=False)
        m.remove_unreferenced_vertices()
        m.export(d / "grey_smooth.glb")
        print(stem, json.dumps(rec)[:600], flush=True)


if __name__ == "__main__":
    main()
