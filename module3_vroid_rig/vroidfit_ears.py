"""Fit the ears to the drawn ears and slide the ear's root down along the head surface.

Four parameters, the same for both ears (mirrored left / right): a uniform scale s about the ear's root, a
flare angle theta about the root's hinge line (the principal axis of the ring where the ear meets the skull),
a vertical shift dy and the ear's length sl along the hinge line, blended per row by a weight rising from 0 on
the root ring to 1 at RAMP head heights from it. Objective, in the drawing's camera: the ear's outer contour
against the drawn ear's (two-way mean distance plus a quarter of the 95th percentile) plus a fold penalty;
coarse grid, then Nelder-Mead.
"""
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.optimize import minimize
from scipy.spatial import cKDTree

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / _d) for _d in ("module1_perception", "module2_vroid_fitter", "module3_vroid_rig", "module4_skin_bake", "evaluation") if str(Path(__file__).resolve().parents[1] / _d) not in sys.path]
import vroidfit_common as vc  # noqa: E402
from m4_eyes import project_np  # noqa: E402

RAMP = 0.08
MU = None
FOLD_DEG, FOLD_W, FOLD_HARD = 12.0, 0.15, 2.0
BOUNDS = {"s": (0.6, 1.3), "theta_deg": (-45.0, 30.0), "dy": (-0.05, 0.05), "sl": (0.7, 1.15)}
SIZE = (1024, 1024)


def raster(xy, F, size=SIZE):
    """Union of the triangles F (all of them: the footprint) at the projected positions xy (crop frame)."""
    im = Image.new("L", size, 0)
    d = ImageDraw.Draw(im)
    for f in F:
        d.polygon([tuple(xy[i]) for i in f], fill=255)
    return np.asarray(im) > 0


def outer_contour(part_m, other_m):
    """Pixels of part_m on the outline of (part_m | other_m) that are not in other_m: the part's free edge."""
    S = part_m | other_m
    edge = S & ~ndimage.binary_erosion(S)
    ys, xs = np.nonzero(edge & part_m & ~other_m)
    return np.stack([xs, ys], 1).astype(np.float64)


def drawn_ears(stem):
    """The drawn ears' outer contour (crop frame): parse classes 7 / 8 bordering the background, per side of the
    head (split at the head mask's centre column).
    """
    p19 = np.asarray(Image.open(vc.M1 / f"{stem}_parse19.png"))
    rgba = np.asarray(Image.open(vc.M0 / f"{stem}.png").convert("RGBA"), np.float32)
    fg = rgba[..., 3] > 127
    ear = np.isin(p19, (7, 8)) & fg
    ear = ndimage.binary_opening(ear, iterations=1)
    bg = ~fg | (p19 == 0)
    edge = ear & ~ndimage.binary_erosion(ear) & ndimage.binary_dilation(bg, iterations=2)
    ys, xs = np.nonzero(edge)
    hm = np.asarray(Image.open(vc.M1 / f"{stem}_head_mask.png").convert("L")) > 127
    cx = float(np.nonzero(hm.any(0))[0].mean()) if hm.any() else 512.0
    P = np.stack([xs, ys], 1).astype(np.float64)
    return {-1: P[P[:, 0] < cx], 1: P[P[:, 0] >= cx]}


class EarFit:
    def __init__(self, T, V, ear_rows_side, base_rows_side, head_F, ear_F_side, pose, stem, Vref=None, skin_F=None):
        self.V0 = V.copy()
        self.pose, self.stem = pose, stem
        self.rows = ear_rows_side
        self.ear_F = ear_F_side
        self.frames, self.w = {}, {}
        Vt = T["V"].astype(np.float64)
        for side, rows in ear_rows_side.items():
            base = base_rows_side[side]
            R0 = V[base].mean(0)
            X = V[base] - R0
            _, vec = np.linalg.eigh(X.T @ X)
            h = vec[:, -1] * (1 if vec[1, -1] >= 0 else -1)
            d, _ = cKDTree(Vt[base]).query(Vt[rows])
            t = np.clip(d / RAMP, 0, 1)
            self.w[side] = (t * t * (3 - 2 * t))[:, None]
            c0 = V[rows].mean(0)
            c1 = R0 + rot(h, math.radians(5.0)) @ (c0 - R0)
            self.frames[side] = (R0, h, 1.0 if (c1[0] - c0[0]) * side > 0 else -1.0)
        xy, _ = project_np(V.astype(np.float32), pose)
        self.head_m = raster(xy, head_F)
        self.fold = None
        if Vref is not None and skin_F is not None:
            from vroidfit_qa_handover import dihedral
            moving = np.concatenate(list(ear_rows_side.values()))
            Fe = skin_F[np.isin(skin_F, moving).any(1)]
            _, a0 = dihedral(Vref, Fe)
            self.fold = (Fe, a0, dihedral)
            from scipy.sparse import coo_matrix, diags
            from scipy.sparse.linalg import factorized
            n = len(V)
            E = np.unique(np.sort(np.concatenate([skin_F[:, [0, 1]], skin_F[:, [1, 2]], skin_F[:, [2, 0]]]), 1), axis=0)
            Adj = coo_matrix((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), shape=(n, n)).tocsr()
            L = (diags(np.asarray(Adj.sum(1)).ravel()) - Adj).tocsc()
            self.free = moving
            Lf = L[:, moving]
            self.wt = np.concatenate([self.w[sd][:, 0] for sd in ear_rows_side])
            self.solve = factorized((Lf.T @ Lf + diags(MU * self.wt)).tocsc()) if MU else None
        self.drawn = drawn_ears(stem)
        self.drawn_tree = {s: cKDTree(P) for s, P in self.drawn.items() if len(P) > 20}
        self.scale_590 = float(vc.m0_map(stem)[1])

    def apply(self, p):
        if getattr(self, "solve", None) is None:
            return self.apply_blend(p)
        s, th, dy, sl = p
        Q = self.apply_blend(p, full=True)
        Tg = (Q - self.V0)[self.free]
        b = MU * self.wt[:, None] * Tg
        V = self.V0.copy()
        V[self.free] += np.stack([self.solve(b[:, k]) for k in range(3)], 1)
        return V

    def apply_blend(self, p, full=False):
        s, th, dy, sl = p
        V = self.V0.copy()
        for side, rows in self.rows.items():
            R0, h, sg = self.frames[side]
            w = np.ones(len(rows)) if full else self.w[side][:, 0]
            P = self.V0[rows] - R0
            a = h / np.linalg.norm(h)
            P = P + np.outer((sl ** w - 1.0) * (P @ a), a)
            ang = sg * math.radians(th) * w
            c, si = np.cos(ang)[:, None], np.sin(ang)[:, None]
            Pr = P * c + np.cross(a, P) * si + np.outer(P @ a, a) * (1 - c)
            V[rows] = R0 + (s ** w)[:, None] * Pr + np.outer(w * dy, [0.0, 1.0, 0.0])
        return V

    def fold_pen(self, V):
        if self.fold is None:
            return 0.0, 0
        Fe, a0, dihedral = self.fold
        _, a1 = dihedral(V, Fe)
        g = a1 - a0
        return float(FOLD_W * np.clip(g - FOLD_DEG, 0, None).sum() + FOLD_HARD * (g > 20).sum()), int((g > 15).sum())

    def contours(self, V):
        xy, _ = project_np(V.astype(np.float32), self.pose)
        return {side: outer_contour(raster(xy, F), self.head_m) for side, F in self.ear_F.items()}

    def distances(self, V):
        """The model -> drawn and drawn -> model contour distances per side (590-px picture)."""
        out = {}
        for side, C in self.contours(V).items():
            if side not in self.drawn_tree or len(C) < 10:
                continue
            dm, _ = self.drawn_tree[side].query(C)
            dd, _ = cKDTree(C).query(self.drawn[side])
            out[side] = (dm / self.scale_590, dd / self.scale_590)
        return out

    def score(self, p):
        lo = np.array([BOUNDS[k][0] for k in ("s", "theta_deg", "dy", "sl")])
        hi = np.array([BOUNDS[k][1] for k in ("s", "theta_deg", "dy", "sl")])
        pen = float(np.sum(np.clip(lo - p, 0, None) + np.clip(p - hi, 0, None))) * 100
        Vp = self.apply(np.clip(p, lo, hi))
        D = self.distances(Vp)
        if not D:
            return 1e3
        tot = 0.0
        for dm, dd in D.values():
            tot += 0.5 * (dm.mean() + dd.mean()) + 0.25 * np.percentile(np.concatenate([dm, dd]), 95)
        return tot / len(D) + pen + self.fold_pen(Vp)[0]

    def fit(self):
        start = np.array([1.0, 0.0, 0.0, 1.0])
        best = (self.score(start), start)
        for s in np.arange(0.70, 1.06, 0.05):
            for th in np.arange(-30.0, 11.0, 5.0):
                for dy in (-0.02, -0.01, 0.0, 0.01, 0.02):
                    for sl in (0.75, 0.85, 0.95, 1.05):
                        p = np.array([s, th, dy, sl])
                        f = self.score(p)
                        if f < best[0]:
                            best = (f, p)
        res = minimize(self.score, best[1], method="Nelder-Mead",
                       options={"xatol": 1e-3, "fatol": 1e-3, "maxiter": 400,
                                "initial_simplex": best[1] + np.array([[0, 0, 0, 0], [0.04, 0, 0, 0], [0, 4.0, 0, 0], [0, 0, 0.01, 0], [0, 0, 0, 0.05]])})
        p = res.x if res.fun < best[0] else best[1]
        return p, float(min(res.fun, best[0])), start


def rot(axis, ang):
    a = axis / np.linalg.norm(axis)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K


def summary(D):
    """Summary of the contour distances D (590-px picture): two-way mean, max and 95th percentile over both
    sides, and mean / max per side; None when D is empty.
    """
    if not D:
        return None
    dm = np.concatenate([v[0] for v in D.values()])
    dd = np.concatenate([v[1] for v in D.values()])
    both = np.concatenate([dm, dd])
    return {"mean_px": round(float(0.5 * (dm.mean() + dd.mean())), 2), "max_px": round(float(both.max()), 2),
            "p95_px": round(float(np.percentile(both, 95)), 2),
            "model_to_drawn_mean_px": round(float(dm.mean()), 2), "drawn_to_model_mean_px": round(float(dd.mean()), 2),
            "per_side": {("L" if s == -1 else "R"): {"mean_px": round(float(0.5 * (v[0].mean() + v[1].mean())), 2),
                                                      "max_px": round(float(max(v[0].max(), v[1].max())), 2)} for s, v in D.items()}}


def ear_contour_metrics(V, F, part, pose, stem):
    """The ear contour numbers of an assembled head (asm.npz rows / faces / parts): the ears' outer contour
    against the drawn ears' in the drawing's camera, 590-px picture (two-way mean, max, p95, per side).
    """
    xy, _ = project_np(np.asarray(V, np.float32), pose)
    head_m = raster(xy, F[np.isin(part, (0, 5))])
    ear_F = F[part == 4]
    side = np.sign(np.asarray(V)[ear_F].mean(1)[:, 0])
    drawn = drawn_ears(stem)
    s590 = float(vc.m0_map(stem)[1])
    D = {}
    for s in (-1, 1):
        C = outer_contour(raster(xy, ear_F[side == s]), head_m)
        if len(C) < 10 or len(drawn[s]) < 20:
            continue
        dm, _ = cKDTree(drawn[s]).query(C)
        dd, _ = cKDTree(C).query(drawn[s])
        D[s] = (dm / s590, dd / s590)
    return summary(D)


SLIDE = {"radius": 0.12, "protect_rims": 0.10, "protect_outline": 0.035, "relax_iters": 25, "relax_lam": 0.5, "allow_face": False}
ROOT_SLIDE_D = (0.0, 0.015, 0.03)


def slide_setup(T, V, base_side, ear_rows_side, F_all, part_name, part, pose, stem, rims_rows):
    """The ring (the ear's rows welded to the skull), the zone (skull-only rows within SLIDE radius of
    the ring by template distance, minus every face-mesh row and the rows near the eye rims and near
    the model's points under the drawn outline marks) and each zone row's weight (smoothstep, 1 on the
    ring -> 0 at the radius), per side.
    """
    Vt = T["V"].astype(np.float64)
    n = len(V)
    face_rows = np.unique(F_all[part_name == "face"])
    skull_rows = np.unique(F_all[part_name == "skull"])
    head_F = F_all[np.isin(part_name, ("face", "skull", "neck"))]
    protect = np.zeros(n, bool)
    if not SLIDE.get("allow_face"):
        protect[face_rows] = True
    cand_rows = np.union1d(skull_rows, face_rows) if SLIDE.get("allow_face") else skull_rows
    d_rim, _ = cKDTree(Vt[rims_rows]).query(Vt[:len(Vt)])
    protect[:len(Vt)] |= d_rim < SLIDE["protect_rims"]
    mk = vc.load_marks(stem, frame="crop")
    xy, Vc = project_np(V.astype(np.float32), pose)
    sil = np.unique(head_F)
    for name in vc.OUTLINE:
        if name not in mk["points"]:
            continue
        p = np.asarray(mk["points"][name], float)
        dd = np.linalg.norm(xy[sil] - p, axis=1)
        near = sil[dd < max(12.0, dd.min() + 4.0)]
        if len(near):
            dn, _ = cKDTree(Vt[near]).query(Vt[:len(Vt)])
            protect[:len(Vt)] |= dn < SLIDE["protect_outline"]
    setup = {"head_F": head_F, "sides": {}}
    for s, ring in base_side.items():
        dr, _ = cKDTree(Vt[ring]).query(Vt[cand_rows])
        zone = cand_rows[(dr < SLIDE["radius"]) & ~protect[cand_rows] & ~np.isin(cand_rows, ring) & (np.sign(Vt[cand_rows, 0]) == s)]
        dz, _ = cKDTree(Vt[ring]).query(Vt[zone])
        t = np.clip(1 - dz / SLIDE["radius"], 0, 1)
        setup["sides"][s] = {"ring": ring, "zone": zone, "w": t * t * (3 - 2 * t), "ear": ear_rows_side[s]}
    return setup


def root_slide(V, d, setup):
    """Slide the ring by d (head heights) down along the original head surface and the zone by d x weight, relax
    the zone's displacement tangentially (each step projected back onto the original surface; ring held) and
    carry the ear rows by the ring's displacement (inverse-distance blend). Returns (vertices, record).
    """
    import trimesh
    from scipy.sparse import coo_matrix
    head_F = setup["head_F"]
    surf = trimesh.Trimesh(V.copy(), head_F, process=False)
    vn = surf.vertex_normals
    n = len(V)
    E = np.unique(np.sort(np.concatenate([head_F[:, [0, 1]], head_F[:, [1, 2]], head_F[:, [2, 0]]]), 1), axis=0)
    A = coo_matrix((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), shape=(n, n)).tocsr()
    deg = np.maximum(np.asarray(A.sum(1)).ravel(), 1)[:, None]
    Vn = V.copy()
    down = np.array([0.0, -1.0, 0.0])
    rec = {"d": d, "d_mm": None}
    moving, ring_all = [], []
    for s, S in setup["sides"].items():
        rows = np.concatenate([S["ring"], S["zone"]])
        w = np.concatenate([np.ones(len(S["ring"])), S["w"]])
        tdir = down - (vn[rows] @ down)[:, None] * vn[rows]
        tdir /= np.maximum(np.linalg.norm(tdir, axis=1, keepdims=True), 1e-9)
        Vn[rows] = trimesh.proximity.closest_point(surf, V[rows] + d * w[:, None] * tdir)[0]
        moving.append(S["zone"])
        ring_all.append(S["ring"])
    zone = np.concatenate(moving)
    for _ in range(SLIDE["relax_iters"]):
        D = Vn - V
        step = SLIDE["relax_lam"] * ((A @ D)[zone] / deg[zone] - D[zone])
        nz = vn[zone]
        step -= (step * nz).sum(1, keepdims=True) * nz
        Vn[zone] = trimesh.proximity.closest_point(surf, Vn[zone] + step)[0]
    ring = np.concatenate(ring_all)
    for s, S in setup["sides"].items():
        Dr = (Vn - V)[S["ring"]]
        dd, jj = cKDTree(V[S["ring"]]).query(V[S["ear"]], k=min(8, len(S["ring"])))
        wgt = 1.0 / np.maximum(dd, 1e-6) ** 2
        Vn[S["ear"]] = V[S["ear"]] + (wgt[..., None] * Dr[jj]).sum(1) / wgt.sum(1, keepdims=True)
    mv = np.linalg.norm(Vn - V, axis=1)
    rec.update({"rows_moved": int((mv > 1e-9).sum()), "ring_move_mean": float(mv[ring].mean()), "zone_rows": int(len(zone))})
    return Vn, rec


def min_angles(V, F):
    """Smallest corner angle (deg) of each triangle."""
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]

    def ang(p, q, r):
        u, v = q - p, r - p
        return np.degrees(np.arccos(np.clip((u * v).sum(1) / np.maximum(np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1), 1e-15), -1, 1)))
    return np.minimum(np.minimum(ang(a, b, c), ang(b, c, a)), ang(c, a, b))
